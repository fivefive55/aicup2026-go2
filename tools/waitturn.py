"""排隊：等別人的工作跑完再開始（start.ps1 開始前呼叫；humansl_extract.py / e2_rank.py 每批開始前也會檢查）。

「別人在跑」的判斷（任一成立就等）：
  1. 有不屬於這次工作的 Python 程式（例如競賽一的訓練 / 抽特徵；CPU 工作 GPU 上看不到，所以要看程序）。
     「屬於這次工作」= 環境變數 AICUP_QUEUE_ROOT 那個程序（start.ps1）底下的子孫，或自己的祖先。
  2. （只在開始前）GPU 真的在忙：10 秒內使用率中位數 ≥ 30%，或顯示記憶體用掉 ≥ 40%。
     不用 nvidia-smi 的程式清單：Windows 上它會把桌面、瀏覽器、Steam 這些只是畫畫面的程式全部列進去，會永遠等下去。
     執行中不檢查 GPU 使用率，因為分不出是不是自己在用。

避免互等（11/16 修正，跟 Windows GPU 機打包用的 kit/_kit/waitturn.py 同一格式；之前賽道一、二同時排隊時互相等對方）：
  - 在共用資料夾 %PUBLIC%\\aicup_queue 放登記檔 <pid>.json：{"pid", "since", "mode"}。
    mode "pre" = 還沒開始、只是在排隊（start.ps1 開始前）；"mid" = 跑到一半的檢查（每批開始前）。
  - 別人的 "pre" 排隊程式不算「在跑」：我是 "mid" → 所有 "pre" 都不用等；我是 "pre" → 只有比我晚來的 "pre" 不用等。
  - "mid" 的一定要等。程序已經不在的登記檔直接刪掉；自己結束時刪掉自己的。

    python tools/waitturn.py           # 等到輪到我們（mode pre）
    python tools/waitturn.py --mid     # 跑到一半的檢查（mode mid）
    python tools/waitturn.py --once    # 只印現在的判斷，不等
"""
import argparse
import atexit
import csv
import io
import json
import os
import statistics
import subprocess
import tempfile
import time

UTIL_BUSY = 30.0   # %
MEM_BUSY = 0.40    # 佔全部顯示記憶體的比例
QDIR = os.path.join(os.environ.get("PUBLIC") or tempfile.gettempdir(), "aicup_queue")


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def processes():
    """{pid: (parent_pid, name, path)}；失敗時回傳空 dict。"""
    cmd = ("[Console]::OutputEncoding=[Text.Encoding]::UTF8; "
           "Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,Name,ExecutablePath | ConvertTo-Csv -NoTypeInformation")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd],
                             capture_output=True, encoding="utf-8-sig", errors="replace", timeout=120).stdout
    except Exception:
        return {}
    res = {}
    for r in csv.DictReader(io.StringIO(out)):
        try:
            res[int(r["ProcessId"])] = (int(r["ParentProcessId"] or 0), (r["Name"] or "").lower(), r["ExecutablePath"] or "")
        except (KeyError, ValueError):
            pass
    return res


# ---------------- 排隊登記 ----------------
_me = None


def register(mode):
    """登記（或改登記）自己的 mode。同一個程序只記第一次的 since（先來先跑）。"""
    global _me
    try:
        os.makedirs(QDIR, exist_ok=True)
        first = _me is None
        _me = dict(pid=os.getpid(), since=time.time() if first else _me["since"], mode=mode)
        p = os.path.join(QDIR, f"{os.getpid()}.json")
        with open(p + ".tmp", "w", encoding="utf-8") as f:
            json.dump(_me, f)
        os.replace(p + ".tmp", p)
        if first:
            atexit.register(unregister)
    except OSError:
        _me = None   # 登記不了就退回舊的行為（只會多等，不會少等）


def unregister():
    try:
        os.remove(os.path.join(QDIR, f"{os.getpid()}.json"))
    except OSError:
        pass


def ignorable(procs):
    """別人的排隊程式裡，可以不用等的 PID（含它的 python 父程序：venv 的 python.exe 會再開一個真正的 python）。"""
    skip = set()
    if _me is None:
        return skip
    try:
        files = [f for f in os.listdir(QDIR) if f.endswith(".json")]
    except OSError:
        return skip
    for f in files:
        p = os.path.join(QDIR, f)
        try:
            with open(p, encoding="utf-8") as fh:
                o = json.load(fh)
            pid, since, mode = int(o["pid"]), float(o["since"]), o.get("mode", "pre")
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if pid == os.getpid():
            continue
        if procs and pid not in procs:           # 程序已經不在：舊登記檔
            try:
                os.remove(p)
            except OSError:
                pass
            continue
        if mode != "pre":
            continue                             # 跑到一半的工作，一定要等
        later = (since, pid) > (_me["since"], _me["pid"])
        if _me["mode"] != "pre" or later:
            skip.add(pid)
            par = procs.get(pid, (0, "", ""))[0]
            if par in procs and procs[par][1].startswith("python"):
                skip.add(par)
    return skip


def other_pythons(procs=None, mode=None):
    """mode 給 "pre" / "mid" 時先登記（每批前的檢查用 "mid"）。"""
    if mode is not None and (_me is None or _me["mode"] != mode):
        register(mode)
    procs = processes() if procs is None else procs
    roots = {os.getpid()}
    if os.environ.get("AICUP_QUEUE_ROOT", "").isdigit():
        roots.add(int(os.environ["AICUP_QUEUE_ROOT"]))
    ours = set()
    p, seen = os.getpid(), set()          # 自己的祖先（venv 的 python.exe 會再開一個真正的 python 當子程序）
    while p in procs and p not in seen:
        ours.add(p)
        seen.add(p)
        p = procs[p][0]
    for pid in procs:                     # roots 的子孫
        p, seen = pid, set()
        while p in procs and p not in seen:
            if p in roots:
                ours.add(pid)
                break
            seen.add(p)
            p = procs[p][0]
    ours |= ignorable(procs)
    return [f"Python：PID {pid} {path or name}" for pid, (_, name, path) in sorted(procs.items())
            if name.startswith("python") and name.endswith(".exe") and pid not in ours]


def gpu_status(seconds=10):
    """(忙不忙, 說明)。沒有 nvidia-smi 時當作不忙。"""
    util, mem, total = [], [], 1.0
    for i in range(seconds):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
            u, m, total = [float(x) for x in out.strip().splitlines()[0].split(",")]
        except Exception:
            return False, "（讀不到 nvidia-smi，略過 GPU 檢查）"
        util.append(u)
        mem.append(m)
        if i + 1 < seconds:
            time.sleep(1)
    u, m = statistics.median(util), statistics.median(mem)
    busy = u >= UTIL_BUSY or m >= MEM_BUSY * total
    return busy, f"GPU 使用率 {u:.0f}%、顯示記憶體 {m / 1024:.1f} / {total / 1024:.1f} GB"


def reasons(check_gpu=True, mode=None):
    res = other_pythons(mode=mode)
    note = ""
    if check_gpu:
        busy, note = gpu_status()
        if busy:
            res.append(f"{note}（門檻：使用率 ≥ {UTIL_BUSY:.0f}% 或記憶體 ≥ {MEM_BUSY:.0%}）")
    return res, note


def wait_turn(check_gpu=True, poll=60, log=_log, mode="pre"):
    """開始前用 mode "pre"（結束時取消登記）；跑到一半的檢查用 "mid"（登記留到程序結束）。"""
    register(mode)
    try:
        shown, last = False, 0.0
        while True:
            res, note = reasons(check_gpu, mode)
            if not res:
                log(f"[排隊] 輪到我們了{'；' + note if note else ''}" if shown else f"[排隊] 沒有別人在跑{'；' + note if note else ''}")
                return
            if not shown or time.time() - last > 1800:   # 第一次、之後每 30 分鐘再印一次在等誰
                log("[排隊] 有別的工作在跑，等它們結束再開始（每分鐘檢查一次；不需要動這個視窗）：")
                for r in res:
                    log(f"        {r}")
                shown, last = True, time.time()
            time.sleep(poll)
    finally:
        if mode == "pre":
            unregister()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--mid", action="store_true", help="跑到一半的檢查（別人的排隊程式不用等）")
    a = ap.parse_args()
    m = "mid" if a.mid else "pre"
    if a.once:
        r, n = reasons(not a.no_gpu, m)
        print(n)
        print("\n".join(r) if r else "沒有別人在跑")
    else:
        wait_turn(not a.no_gpu, mode=m)
