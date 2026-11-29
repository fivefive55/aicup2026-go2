"""E1：KataGo Human SL 網路在各棋力 profile 下，目標玩家每一手的對數機率。

依據：arXiv 2505.00279（Policies of Multiple Skill Levels for Better Strength Estimation in Games）
用 KataGo Human SL 各棋力 profile 下「實際落子機率」的幾何平均當特徵。
模型：KataGo b18c384nbt-humanv0.ckpt（v1.15.0 release，KataGo Neural Network License）；
程式：third_party/katago/python（KataGo v1.15.3，MIT），只 import、不修改。

一盤棋的輸出（給 rank_eval 類的合併器用）：
  sums[profile, 段]：目標玩家在該段所有手的 log p 加總；段 = 第 1–50 手 / 51–150 / 151 以後（整盤手數）
  cnts[段]：該段的手數
  top1[profile]：目標玩家的手剛好是該 profile 第一選擇的次數
"""
import os
import re
import sys
import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "third_party", "katago", "python"))

from board import Board  # noqa: E402  (KataGo)
from features import Features  # noqa: E402
from gamestate import GameState  # noqa: E402
from sgfmetadata import SGFMetadata  # noqa: E402

MOVE = re.compile(r";([BW])\[([a-s]{0,2})\]")
HDRE = re.compile(r"HD\[(\d+)\]")
PHASES = (50, 150)  # 段的分界（整盤第幾手）

# 本比賽 10 級的中心 → KataGo 的 rank：D=10–12k、C=7–9k、B=4–6k、A=1–3k、1D–6D；再加兩端
DEFAULT_PROFILES = ["14k", "11k", "8k", "5k", "2k", "1d", "2d", "3d", "4d", "5d", "6d", "8d"]
SOURCES = {"ogs": 1, "kgs": 2, "fox": 3}
SOURCE_DATE = {"ogs": datetime.date(2022, 6, 1), "kgs": datetime.date(2018, 6, 1), "fox": datetime.date(2018, 6, 1)}


def inv_rank(r):
    """KataGo humanslnet_gui 的編號：1 = 9d … 9 = 1d、10 = 1k … 21 = 12k。"""
    n = int(r[:-1])
    return 10 - n if r.endswith("d") else 9 + n


def meta_rows(profiles, source, opp_same=True):
    """每個 profile、每種「輪到誰下」的 192 維中繼資料 → array[profile, 2(黑/白輪到), 192]。"""
    out = np.zeros((len(profiles), 2, SGFMetadata.METADATA_INPUT_NUM_CHANNELS), dtype=np.float32)
    for i, r in enumerate(profiles):
        k = inv_rank(r)
        m = SGFMetadata(
            inverseBRank=k, inverseWRank=k, bIsHuman=True, wIsHuman=True,
            bRankIsUnknown=False, wRankIsUnknown=not opp_same,
            gameIsUnrated=False, gameRatednessIsUnknown=False,
            tcIsUnknown=True, gameDate=SOURCE_DATE[source], source=SOURCES[source],
        )
        for j, pla in enumerate((Board.BLACK, Board.WHITE)):
            if not opp_same:  # 對手棋力未知：讓「對手」那一邊標成未知
                m.bRankIsUnknown, m.wRankIsUnknown = (pla == Board.WHITE), (pla == Board.BLACK)
            out[i, j] = m.get_metadata_row(nextPlayer=pla, boardArea=361)
    return out


def rules_for(hd):
    r = dict(GameState.RULES_JAPANESE)
    r["whiteKomi"] = 6.5 if hd == 0 else 0.5  # Q&A Q12/Q13：互先 6.5；讓先不貼目、和棋白勝
    return r


def game_positions(sgf, target, features, include_opp=False, max_moves=None):
    """重播一盤棋，回傳目標玩家（include_opp 時也含對手）每一手之前的輸入特徵。
    回傳 bins[N,C,19,19]、globs[N,G]、move_pos[N]、is_target[N]、pla[N](0 黑 1 白)、move_no[N]。"""
    h = HDRE.search(sgf)
    hd = int(h.group(1)) if h else 0
    gs = GameState(19, rules_for(hd))
    tcol = Board.BLACK if target == "B" else Board.WHITE
    bins, globs, mpos, ist, plas, mno = [], [], [], [], [], []
    for n, (c, m) in enumerate(MOVE.findall(sgf), start=1):
        if max_moves and n > max_moves:
            break
        pla = Board.BLACK if c == "B" else Board.WHITE
        if len(m) == 2:
            loc = gs.board.loc(ord(m[0]) - 97, ord(m[1]) - 97)
        else:
            loc = Board.PASS_LOC
        if gs.board.pla != pla:  # 棋譜連下同色（不常見）：KataGo 的盤面要指定輪誰
            gs.board.set_pla(pla)
        want = (pla == tcol) or include_opp
        if want and loc != Board.PASS_LOC:
            b, g = gs.get_input_features(features)
            bins.append(b[0].astype(np.uint8))  # 輸入都是 0/1 → 省記憶體
            globs.append(g[0])
            mpos.append(features.loc_to_tensor_pos(loc, gs.board))
            ist.append(pla == tcol)
            plas.append(0 if pla == Board.BLACK else 1)
            mno.append(n)
        try:
            gs.play(pla, loc)
        except Exception:  # 不合法的手（理論上不會）：這盤到此為止
            break
    if not bins:
        return None
    return (np.stack(bins), np.stack(globs).astype(np.float32), np.array(mpos), np.array(ist),
            np.array(plas), np.array(mno))


def phase_of(move_no):
    return np.searchsorted(np.array(PHASES), move_no, side="left").clip(0, len(PHASES))


class _RestrictedPickle:
    """只允許 PyTorch 自己的張量重建函式與 OrderedDict / defaultdict / float 的 unpickler。
    PyTorch 的 weights_only 載入不支援 defaultdict（檢查點的 metrics 欄位用到），
    但也不要用完全不設限的 pickle：其他任何類別一律拒絕，避免執行任意程式。"""
    import pickle as _p
    ALLOWED = {("collections", "OrderedDict"), ("collections", "defaultdict")}
    ALLOWED |= {(m, n) for m in ("builtins", "__builtin__") for n in ("float", "int", "set")}  # __builtin__ = 舊協定的名字

    class Unpickler(_p.Unpickler):
        def find_class(self, module, name):
            if module == "torch" or module.startswith("torch.") or (module, name) in _RestrictedPickle.ALLOWED:
                return super().find_class(module, name)
            raise _RestrictedPickle._p.UnpicklingError(f"拒絕載入 {module}.{name}")

    load = staticmethod(_p.load)
    __name__ = "restricted_pickle"


def load(ckpt, device):
    """載入 KataGo 檢查點（同 KataGo 的 load_model.py，只是改用受限的 unpickler）。"""
    import torch
    import load_model as LM
    from model_pytorch import Model
    sd = torch.load(ckpt, map_location="cpu", weights_only=False, pickle_module=_RestrictedPickle)
    model = Model(sd["config"], 19)
    model.initialize()
    model.load_state_dict(LM.load_model_state_dict(sd))
    model.to(device)
    model.eval()
    return model


def policy_logp(model, bins, globs, metas, batch=256):
    """bins[N,...]、metas[N,192] → 主策略頭的 log softmax [N,362]。"""
    import torch
    out = []
    with torch.no_grad():
        for s in range(0, len(bins), batch):
            b = torch.as_tensor(bins[s:s + batch], dtype=torch.float32, device=model.device)
            g = torch.as_tensor(globs[s:s + batch], dtype=torch.float32, device=model.device)
            m = torch.as_tensor(metas[s:s + batch], dtype=torch.float32, device=model.device)
            outputs = model(b, g, input_meta=m)
            logits = model.postprocess_output(outputs)[0][0][:, 0, :]  # 主頭、第 0 個策略輸出
            out.append(torch.log_softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(out)
