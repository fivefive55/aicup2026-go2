"""（2026/11/15 從比賽一 AICUP2026_圍棋玩家辨識/tools/habits.py 原樣複製，給 tools/oid2.py 抽習慣 token 用；比賽一的檔案不動。）"""
"""玩家習慣統計：不用神經網路、只用 CPU 的辨識方法（本機驗證 0.9726，hung_sk 重排 0.9935）。

每位候選人用他的 100 盤黑棋統計下面幾種習慣的出現次數，往「全體黑棋」的分布平滑（naive Bayes），
題目的每盤棋算「是這位候選人下的」對「是一般玩家下的」的對數似然比，各習慣加權後加總就是分數。

預設使用的習慣與權重（--features 沒指定時，見 DEFAULT）：
  open ×1   開局：黑棋第 1–5 手下在哪；以及在完全相同的前面手順之後下在哪（定石 / 開局手順的選擇）
  hd ×2     讓子：這盤是 HD 幾
  opp ×1    全盤：黑棋每一手相對「對手上一手」的位移（貼著下、跳、脫先…）
  own ×1    全盤：黑棋每一手相對「自己上一手」的位移
  len ×1    盤長：手數分組
  pat ×0.3  黑棋每一手周圍 3×3 的棋形（8 個鄰點：空 / 己 / 敵 / 盤外；不提子的近似盤面、旋轉翻轉視為同一形）
            每手都算一次、數量是其他習慣的上百倍，所以權重要低；權重 1 反而變差
試過但沒採用（tools/habit_bench.py 在多份驗證集上比較）：
  open_hd  讓子棋（HD 2–9）的開局另外統計（官方 Q&A Q13）：不重排略好、重排後略差，差異在雜訊內
  open_b10 黑棋第 6–10 手的開局手順：變差（逐題 +16 / -61）
  patc     pat 改用有提子的正確盤面：跟 pat 差不多（+55 / -47），計算慢 4.5 倍
  wpat     對手每一手的 3×3 棋形（棋力線索）：dev 進步（×0.1：+62 / -36，主要在加難版），
           但保留驗證集反而略差（+1 / -4），不採用
  wopen    對手的開局（常遇到同一批對手？）：明顯變差（×0.5：+47 / -148）
  全體分布從 12 萬盤加到 40 萬盤：幾乎一樣（0.9106 → 0.9110），維持 12 萬盤（快 3 倍）

依據：西洋棋與圍棋的玩家辨識研究都發現開局最有辨識度（McIlroy-Young et al. 2021；Lin 2025）。

    # 正式測試：輸出 scores_public.npz / scores_private.npz 與不重排的提交檔
    python tools/habits.py --train training --tests tests --scores-dir out --out habit_none.csv
    # 本機驗證集（全體分布要排除驗證玩家）
    python tools/habits.py --train training --tests local_val --splits val --holdout-dir local_val --scores-dir out
    # 指定習慣與權重
    python tools/habits.py ... --features open_hd=1,hd=1,opp=1,own=1,len=1

輸出的 npz 格式與 predict_player.py 相同，可以直接給 rerank.py 做重排序或跟神經網路合併。
"""
import argparse
import glob
import os
import re
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

# 2026/11/04 用 tools/habit_bench.py 挑的：5 份 dev 驗證集（含加難版）上 pat 0.2–0.4、hd ×2 都穩定進步，
# 保留的 2 份驗證集確認：不重排 0.9697 → 0.9848（逐題 +22 / -2），hung_sk 0.9978 → 1.0000
DEFAULT = {"open": 1.0, "hd": 2.0, "opp": 1.0, "own": 1.0, "len": 1.0, "pat": 0.3}
# patc（有提子的盤面）也能用，但 5 份 dev 驗證集上跟 pat 差不多（逐題 +55 / -47）、計算慢 4.5 倍，所以不放進評估清單
ALL_FEATS = ("open", "open_hd", "open_b10", "hd", "opp", "own", "len", "pat", "wpat", "wopen", "copen")
SET_FEATS = {"open", "open_hd", "open_b10", "hd", "len", "wopen"}  # 每盤最多算一次；其他是計數
ALPHA = {"open": 1.0, "open_hd": 1.0, "open_b10": 1.0, "hd": 10.0, "opp": 50.0, "own": 50.0, "len": 10.0,
         "pat": 50.0, "patc": 50.0, "wpat": 50.0, "wopen": 1.0, "copen": 1.0}
# 新增測試集（候選 10 盤）用的組合：2026/11/13 在 v3 評估池（598 候選、按玩家分折）開發折 0–2 上挑的
#   重挑權重 0.2966 → 0.3215；再加 copen（角部對齊開局）→ 0.4086（三折 +0.074～+0.094）
NEW_FORMAT = {"open": 1.0, "hd": 4.0, "opp": 0.5, "own": 0.5, "pat": 0.3, "copen": 1.0}
COPEN_FIRST, COPEN_LOCAL = 50, 8  # 前 50 手（雙方）、每個角的前 8 手；在開發折上從 30/6、50/8、80/10 挑的
OPEN_MOVES = 5
MOVE = re.compile(r";([BW])\[([a-s]{0,2})\]")
HD = re.compile(r"HD\[(\d+)\]")
COORD = {ch: i for i, ch in enumerate("abcdefghijklmnopqrs")}
NEIGH = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
# 3×3 鄰點的 8 種對稱（旋轉 / 翻轉）：每種對稱把 NEIGH 的第 i 格換到哪一格
_SYM = []
for fx in (1, -1):
    for fy in (1, -1):
        for swap in (False, True):
            perm = []
            for dx, dy in NEIGH:
                x, y = dx * fx, dy * fy
                if swap:
                    x, y = y, x
                perm.append(NEIGH.index((x, y)))
            _SYM.append(perm)
# 棋形編碼成 8 位的 4 進位數，事先算好每個編碼的「對稱下最小編碼」，抽特徵時查表就好
_CANON = []
for code in range(4 ** 8):
    cells = [(code >> (2 * i)) & 3 for i in range(8)]
    _CANON.append(min(sum(cells[perm[i]] << (2 * i) for i in range(8)) for perm in _SYM))


# 有提子的盤面（patc 用）：19×19 攤平成 361 格，0 空 / 1 黑 / 2 白
_NB4 = [[(x + dx) * 19 + y + dy for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)) if 0 <= x + dx < 19 and 0 <= y + dy < 19]
        for x in range(19) for y in range(19)]


def _play(board, idx, c):
    """在 idx 下 c 色，提掉沒有氣的敵子。"""
    board[idx] = c
    o = 3 - c
    for n in _NB4[idx]:
        if board[n] != o:
            continue
        group, stack, alive = {n}, [n], False
        while stack and not alive:
            for m in _NB4[stack.pop()]:
                if board[m] == 0:
                    alive = True
                    break
                if board[m] == o and m not in group:
                    group.add(m)
                    stack.append(m)
        if not alive:
            for m in group:
                board[m] = 0


def _shape(get, x, y, swap):
    """(x, y) 周圍 3×3 的棋形編碼（對稱下取最小）；swap=True 時黑白對調（從白方的角度看）。"""
    code = 0
    for i, (dx, dy) in enumerate(NEIGH):
        a, b = x + dx, y + dy
        v = 3 if not (0 <= a < 19 and 0 <= b < 19) else get(a, b)
        if swap and v in (1, 2):
            v = 3 - v
        code |= v << (2 * i)
    return _CANON[code]


def rel(a, b, lim=3):
    dx, dy = b[0] - a[0], b[1] - a[1]
    return "far" if max(abs(dx), abs(dy)) > lim else f"{dx},{dy}"


def parse_features(text):
    """'open=1,hd=1' → {'open': 1.0, 'hd': 1.0}"""
    if not text:
        return dict(DEFAULT)
    if text == "new":  # 新增測試集（候選 10 盤）用的組合
        return dict(NEW_FORMAT)
    out = {}
    for part in text.split(","):
        name, _, w = part.partition("=")
        name = name.strip()
        if name not in ALL_FEATS:
            raise SystemExit(f"不認得的習慣 {name}；可用：{', '.join(ALL_FEATS)}")
        out[name] = float(w) if w else 1.0
    return out


# --canonical：每盤棋先轉到「統一方向」再算習慣，開局與位移就不受棋盤旋轉 / 翻轉影響
# （題目棋譜如果被主辦單位隨機旋轉，原本的開局位置會全部對不上；見 tools/detect.py 的旋轉偵測）
CANONICAL = False
CANON_MOVES = 10
# 開局分數的分母用「同色盤數」（--open-color 開啟；只有黑棋時兩種做法完全相同）。
# 2026/11/12 實測（v2 題庫三份平均）：同色分母 習慣 0.339 → 0.285、合併 0.482 → 0.469，反而變差 → 預設維持總盤數。
# 原因：總盤數當分母等於隱含「這位候選人多常執白」，而執色比例本身是玩家特徵（執色多半由雙方棋力差決定）。
COLOR_DENOM = False
_L = "abcdefghijklmnopqrs"
_D4 = [(fx, fy, sw) for fx in (False, True) for fy in (False, True) for sw in (False, True)]


def _tf(x, y, t):
    fx, fy, sw = t
    x, y = (18 - x if fx else x), (18 - y if fy else y)
    return (y, x) if sw else (x, y)


def canonical(sgf):
    """8 種對稱裡，挑「前 CANON_MOVES 手座標序列」字典序最小的那一種，套用到整盤棋。"""
    pts = [(COORD[m[0]], COORD[m[1]]) for _, m in MOVE.findall(sgf) if len(m) == 2][:CANON_MOVES]
    if not pts:
        return sgf
    best = min(_D4, key=lambda t: [_tf(x, y, t) for x, y in pts])
    if best == (False, False, False):
        return sgf

    def sub(mt):
        m = mt.group(2)
        if len(m) != 2:
            return mt.group(0)
        x, y = _tf(COORD[m[0]], COORD[m[1]], best)
        return f";{mt.group(1)}[{_L[x]}{_L[y]}]"
    return MOVE.sub(sub, sgf)


def copen_tokens(sgf, me):
    """角部對齊的開局（2026/11/13；審查建議）：整盤前 COPEN_FIRST 手（雙方）依位置分到四個角
    （座標 0–8 / 10–18，第 9 線不算），每個角轉到標準方向（角在 (0,0)），再用該角第一手決定要不要沿對角線翻轉；
    角內手順記成「我 M / 對手 O」、不分黑白 → 四個角、黑白的樣本可以互相累積（候選人只有 10 盤時很重要）。
    我在這個角的每一手（角內前 COPEN_LOCAL 手）產生一個 token：角內前面的手順 > 我這手。"""
    me = "W" if str(me).upper().startswith("W") else "B"
    seqs, swap = {}, {}
    for n, (c, m) in enumerate(MOVE.findall(sgf)):
        if n >= COPEN_FIRST:
            break
        if len(m) != 2:
            continue
        x, y = COORD[m[0]], COORD[m[1]]
        if x == 9 or y == 9:
            continue
        key = (x > 9, y > 9)
        lx, ly = (18 - x if x > 9 else x), (18 - y if y > 9 else y)
        seq = seqs.setdefault(key, [])
        if not seq:
            swap[key] = lx > ly
        if swap[key]:
            lx, ly = ly, lx
        seq.append(("M" if c == me else "O", lx, ly))
    toks = []
    for seq in seqs.values():
        for i, (who, lx, ly) in enumerate(seq[:COPEN_LOCAL]):
            if who == "M":
                # 2026/11/13 修正（審查都指出）：第一手在對角線上（星位、三三）時，原本用第一手決定翻轉會失效；
                # 改成「到這手為止的角內手順」兩種對角翻轉各寫一次、取字典序小的 → 完全對稱、不用未來棋步。
                # v3 開發折：習慣 0.4086 → 0.4175（三折都正）
                reps = []
                for sw in (False, True):
                    tr = [(w, b, a) if sw else (w, a, b) for w, a, b in seq[:i + 1]]
                    reps.append((tr[:-1], tr[-1]))
                pre_t, last = min(reps)
                toks.append("C:" + "".join(f"{w}{a},{b};" for w, a, b in pre_t) + f">{last[1]},{last[2]}")
    return toks


def feats(sgf, names, me="B"):
    """一盤棋 → {習慣名: token 清單}。copen 另外算，其他見 _feats_core。"""
    out = _feats_core(sgf, [n for n in names if n != "copen"], me)
    if "copen" in names:
        out["copen"] = copen_tokens(sgf, me)
    return out


def _feats_core(sgf, names, me="B"):
    """一盤棋 → {習慣名: token 清單}，只算 names 裡的習慣。me = 這位玩家在這盤的執色（2026/11/11 新增測試集有執白）。
    執白時：統計白棋的手；開局 token 前面加 W（黑白開局不能混）；位移、棋形、盤長、讓子跟執黑共用 token
    （棋形已經是從自己的角度看，候選人只有 10 盤時共用能多一倍樣本）。me="B" 時跟原本完全一樣。"""
    if CANONICAL:
        sgf = canonical(sgf)
    me = "W" if str(me).upper().startswith("W") else "B"
    if me == "W":
        out = _feats_white(sgf, names)
        return out
    out = {n: [] for n in names}
    h = HD.search(sgf)
    hd = int(h.group(1)) if h else -1
    want_pat, want_patc, want_wpat = "pat" in out, "patc" in out, "wpat" in out
    board = {} if (want_pat or want_wpat) else None  # 近似盤面：不處理提子
    cboard = [0] * 361 if want_patc else None      # 有提子的盤面
    get = (lambda a, b: board.get((a, b), 0)) if board is not None else None
    cget = (lambda a, b: cboard[a * 19 + b]) if cboard is not None else None
    prefix, nb, nw, last_opp, last_own, n_moves = [], 0, 0, None, None, 0
    for color, m in MOVE.findall(sgf):
        p = (COORD[m[0]], COORD[m[1]]) if len(m) == 2 else None  # 空的是虛手
        n_moves += 1
        if color == "B":
            nb += 1
            if p is not None:
                if nb <= OPEN_MOVES:
                    a_tok, b_tok = f"A{nb}:{p}", f"B:{prefix}>{p}"
                    if "open" in out:
                        out["open"] += [a_tok, b_tok]
                    if "open_hd" in out:
                        pre = "h" if hd >= 2 else ""
                        out["open_hd"] += [pre + a_tok, pre + b_tok]
                elif nb <= 10 and "open_b10" in out:
                    out["open_b10"].append(f"B:{prefix}>{p}")
                if last_opp is not None and "opp" in out:
                    out["opp"].append(rel(last_opp, p))
                if last_own is not None and "own" in out:
                    out["own"].append(rel(last_own, p))
                if want_pat:
                    out["pat"].append(_shape(get, p[0], p[1], False))
                if want_patc:
                    out["patc"].append(_shape(cget, p[0], p[1], False))
                last_own = p
        elif p is not None:
            last_opp = p
            nw += 1
            if want_wpat:
                out["wpat"].append(_shape(get, p[0], p[1], True))
            if nw <= OPEN_MOVES and "wopen" in out:
                out["wopen"] += [f"A{nw}:{p}", f"B:{prefix}>{p}"]
        if p is not None:
            if board is not None:
                board[p] = 1 if color == "B" else 2
            if cboard is not None:
                _play(cboard, p[0] * 19 + p[1], 1 if color == "B" else 2)
        if len(prefix) < 20:
            prefix = prefix + [color + str(p)]
    if "hd" in out:
        out["hd"].append(f"HD{hd if hd >= 0 else 'x'}")
    if "len" in out:
        out["len"].append(f"L{min(n_moves // 40, 8)}")
    return out


def _feats_white(sgf, names):
    """執白那盤：跟 feats 的執黑版同一套規則，只是「自己」換成白棋。"""
    out = {n: [] for n in names}
    h = HD.search(sgf)
    hd = int(h.group(1)) if h else -1
    board = {} if "pat" in out else None
    get = (lambda a, b: board.get((a, b), 0)) if board is not None else None
    prefix, nw, last_opp, last_own, n_moves = [], 0, None, None, 0
    for color, m in MOVE.findall(sgf):
        p = (COORD[m[0]], COORD[m[1]]) if len(m) == 2 else None
        n_moves += 1
        if color == "W":
            nw += 1
            if p is not None:
                if nw <= OPEN_MOVES and "open" in out:
                    out["open"] += [f"WA{nw}:{p}", f"WB:{prefix}>{p}"]
                if last_opp is not None and "opp" in out:
                    out["opp"].append(rel(last_opp, p))
                if last_own is not None and "own" in out:
                    out["own"].append(rel(last_own, p))
                if board is not None:
                    out["pat"].append(_shape(get, p[0], p[1], True))
                last_own = p
        elif p is not None:
            last_opp = p
        if p is not None and board is not None:
            board[p] = 1 if color == "B" else 2
        if len(prefix) < 20:
            prefix = prefix + [color + str(p)]
    if "hd" in out:
        out["hd"].append(f"HD{hd if hd >= 0 else 'x'}")
    if "len" in out:
        out["len"].append(f"L{min(n_moves // 40, 8)}")
    return out


def count(sgfs, names):
    """一組棋譜的 token 計數與總數（set 型每盤算一次）。元素可以是 sgf 字串（當成執黑）或 (sgf, 執色)。"""
    cnt = {n: Counter() for n in names}
    tot = Counter()
    for s in sgfs:
        s, me = (s, "B") if isinstance(s, str) else s
        if "open" in names:
            # 開局 token 黑白分開（白棋加 W 前綴），分母也要用同色盤數（2026/11/12 審查指出）
            tot["open#" + ("W" if str(me).upper().startswith("W") else "B")] += 1
        for n, toks in feats(s, names, me).items():
            toks = set(toks) if n in SET_FEATS else toks
            cnt[n].update(toks)
            tot[n] += 1 if n in SET_FEATS else len(toks)
    return cnt, tot


def background(train_dir, holdout, per_file, seed, names, colors=("B",)):
    """全體分布：每個等級檔、每種執色各抽 per_file 盤（排除驗證玩家）。colors=("B",) 時跟原本完全一樣。"""
    files = sorted(f for f in glob.glob(os.path.join(train_dir, "train_*.csv")) if not os.path.basename(f).startswith("._"))
    if not files:
        raise SystemExit(f"{train_dir} 裡找不到 train_*.csv")
    sgfs = []
    for f in files:
        d = pd.read_csv(f, usecols=["player_id", "color", "sgf_content"], dtype=str)
        for col in colors:
            dc = d[(d["color"] == col) & ~d["player_id"].isin(holdout)]
            picked = dc["sgf_content"].sample(n=min(per_file, len(dc)), random_state=seed).tolist()
            sgfs += picked if col == "B" else [(s, col) for s in picked]
    return count(sgfs, names)


def feature_scores(cand, test, bg, names):
    """每個習慣各自的分數矩陣 {習慣: 題目×候選人}，以及 question_ids、candidate_ids。"""
    g_cnt, g_tot = bg
    cids = sorted(cand["player_id"].unique())
    cidx = {c: i for i, c in enumerate(cids)}
    c_cnt = {n: defaultdict(lambda: np.zeros(len(cids))) for n in names}
    c_tot = {n: np.zeros(len(cids)) for n in names}
    ccol = cand["color"] if "color" in cand.columns else ["B"] * len(cand)
    c_open = {"B": np.zeros(len(cids)), "W": np.zeros(len(cids))}  # 每位候選人的同色盤數（開局分母）
    for pid, s, me in zip(cand["player_id"], cand["sgf_content"], ccol):
        j = cidx[pid]
        c_open["W" if str(me).upper().startswith("W") else "B"][j] += 1
        for n, toks in feats(s, names, me).items():
            toks = set(toks) if n in SET_FEATS else toks
            for t in toks:
                c_cnt[n][t][j] += 1
            c_tot[n][j] += 1 if n in SET_FEATS else len(toks)

    qids = test["question_id"].tolist()
    S = {n: np.zeros((len(qids), len(cids))) for n in names}
    zero = np.zeros(len(cids))
    for qi, (_, r) in enumerate(test.iterrows()):
        games = [(r[f"sgf_{i}"], r.get(f"color_{i}", "B")) for i in range(1, int(r["num_games"]) + 1)]
        q_cnt, _ = count(((g, c if isinstance(c, str) and c else "B") for g, c in games if isinstance(g, str) and g.strip()), names)
        for n in names:
            a = ALPHA[n]
            for t, k in q_cnt[n].items():
                den_c, den_g = c_tot[n], g_tot[n]
                if n == "open" and COLOR_DENOM:
                    col = "W" if t.startswith("W") else "B"
                    den_c = c_open[col]
                    den_g = g_tot.get("open#" + col, 0) or g_tot[n]
                pg = (g_cnt[n].get(t, 0) + 0.5) / den_g
                n_c = c_cnt[n].get(t, zero)
                S[n][qi] += k * (np.log(n_c + a * pg) - np.log(den_c + a) - np.log(pg))
    return S, qids, cids


def split_file(tests, kind, split):
    """kind = test / candidates。split 寫 public、private、val；新增測試集寫 2_public、2_private
    （對應 player_identification_test2_public.csv / candidates2_public.csv）。"""
    if split.startswith("2_"):
        return os.path.join(tests, f"player_identification_{kind}2_{split[2:]}.csv")
    return os.path.join(tests, f"player_identification_{kind}_{split}.csv")


def combine(S, weights):
    return sum(w * S[n] for n, w in weights.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="training")
    ap.add_argument("--tests", default="tests")
    ap.add_argument("--splits", nargs="+", default=["public", "private"])
    ap.add_argument("--holdout-dir", help="本機驗證集資料夾：全體分布排除 holdout_players.txt 裡的玩家")
    ap.add_argument("--features", help="習慣與權重，例如 open=1,hd=1,opp=1,own=1,len=1（預設就是這組）")
    ap.add_argument("--scores-dir", default=".")
    ap.add_argument("--out", help="不重排的提交檔（每題取分數最高的 5 位）")
    ap.add_argument("--bg-per-file", type=int, default=12000, help="全體分布每個等級檔抽幾盤黑棋")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--canonical", action="store_true", help="每盤棋先轉到統一方向（題目被旋轉 / 翻轉時用）")
    ap.add_argument("--colors", choices=["B", "BW"], default="B",
                    help="全體分布要抽哪些執色：B = 只有黑棋（原測試集）；BW = 黑白都抽（新增測試集有執白）")
    ap.add_argument("--open-color", action="store_true", help="開局分母改用同色盤數（11/12 實測變差，對照用）")
    args = ap.parse_args()
    global CANONICAL, COLOR_DENOM
    CANONICAL = args.canonical
    COLOR_DENOM = args.open_color

    weights = parse_features(args.features)
    names = list(weights)
    holdout = set()
    if args.holdout_dir:
        with open(os.path.join(args.holdout_dir, "holdout_players.txt"), encoding="utf-8") as f:
            holdout = set(f.read().split())
    t0 = time.time()
    bg = background(args.train, holdout, args.bg_per_file, args.seed, names, tuple(args.colors))
    print(f"習慣：{', '.join(f'{n}×{w:g}' for n, w in weights.items())}")
    print(f"全體分布：{args.bg_per_file * 10:,} 盤黑棋以內  {time.time() - t0:.0f} 秒", flush=True)

    os.makedirs(args.scores_dir, exist_ok=True)
    rows = []
    for split in args.splits:
        cand = pd.read_csv(split_file(args.tests, "candidates", split), dtype=str)
        test = pd.read_csv(split_file(args.tests, "test", split), dtype=str)
        S, qids, cids = feature_scores(cand, test, bg, names)
        total = combine(S, weights)
        np.savez(os.path.join(args.scores_dir, f"scores_{split}.npz"), scores=total,
                 question_ids=np.array(qids), candidate_ids=np.array(cids))
        for qid, row in zip(qids, np.argsort(-total, axis=1)[:, :5]):
            rows.append([qid] + [cids[j] for j in row])
        print(f"  {split}：{len(qids)} 題、{len(cids)} 位候選人，已存 scores_{split}.npz  {time.time() - t0:.0f} 秒", flush=True)

    if args.out:
        sub = pd.DataFrame(rows, columns=["question_id"] + [f"top_{i}" for i in range(1, 6)])
        sub.to_csv(args.out, index=False)
        print(f"寫出 {args.out}（{len(sub)} 列）")


if __name__ == "__main__":
    main()
