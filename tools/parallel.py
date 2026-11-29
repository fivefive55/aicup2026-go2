"""不怕 worker 意外死掉的多進程池。

multiprocessing.Pool 的 worker 若被系統殺掉或當掉（例如 0xc0000005），主程式不會報錯，
而是永遠等那份沒做完的工作。這裡改用 ProcessPoolExecutor：worker 一死就會丟出
BrokenProcessPool，我們重開進程池，把同一批工作重做一次。

做的事必須「重做也沒關係」（抽特徵會跳過已寫好的檔、推論只是重算），所以可以安全重試。
只有「同一批連續失敗」超過 max_restarts 次才放棄；累計次數不設上限
（Windows GPU 機 推論時 5 分鐘死 9 次，舊版累計 20 次就放棄，長時間的工作一定跑不完）。
"""
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool


class ResilientPool:
    def __init__(self, nproc, initializer=None, initargs=(), max_restarts=10):
        self.nproc = nproc
        self.initializer = initializer
        self.initargs = initargs
        self.max_restarts = max_restarts  # 同一批連續失敗的上限
        self.restarts = 0                 # 累計重開次數（只用來回報）
        self._ex = self._new()

    def _new(self):
        return ProcessPoolExecutor(self.nproc, initializer=self.initializer, initargs=self.initargs)

    def map(self, fn, items, chunksize=16):
        """跟 Pool.map 一樣回傳 list（順序與 items 相同）；worker 死掉就重開池子整批重做。"""
        items = list(items)
        fails = 0
        while True:
            try:
                return list(self._ex.map(fn, items, chunksize=chunksize))
            except BrokenProcessPool as e:
                self.restarts += 1
                fails += 1
                print(f"  [警告] 有 worker 意外結束，重開進程池並重做這一批"
                      f"（這一批第 {fails}/{self.max_restarts} 次，累計 {self.restarts} 次）{self._why(e)}", flush=True)
                if fails > self.max_restarts:
                    raise
                self._ex.shutdown(wait=False, cancel_futures=True)
                time.sleep(2)
                self._ex = self._new()

    def _why(self, e):
        """死因：worker 的結束代碼（0xC0000005 = 存取違規）；主程式收結果時出錯的話附上原因。
        其他 worker 是被執行器順手關掉的（代碼 -15），不列出。"""
        procs = getattr(self._ex, "_processes", None) or {}
        codes = sorted({p.exitcode for p in list(procs.values()) if p.exitcode not in (None, 0, -15)})
        parts = [f"結束代碼 {', '.join(hex(c & 0xFFFFFFFF) if abs(c) > 255 else str(c) for c in codes)}"] if codes else []
        if e.__cause__ is not None:
            lines = [s for s in str(e.__cause__).strip().splitlines() if s.strip() and s.strip() != "'''"]
            if lines:
                parts.append(f"原因 {lines[-1].strip()}")
        return f"：{'；'.join(parts)}" if parts else ""

    def close(self):
        try:
            self._ex.shutdown(wait=True, cancel_futures=True)
        except TypeError:   # Python 3.8（Linux GPU 伺服器）沒有 cancel_futures
            self._ex.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
