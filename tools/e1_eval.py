"""E1 本機驗證：KataGo Human SL 特徵（results/e1_features.npz）→ 合併器 → 官方分數。

驗證玩家：每個等級 200 位 × 每人同一執色 20 盤（humansl_extract.py 選的），玩家依 md5 分 5 折（跟 rank_habits 同一個切法）。
出題照正式測試：每題同一位玩家、同一執色，盤數 5 / 10 / 15 / 20 各 1/4；每個等級題數相同、每位玩家一份裡最多一題
（每折每級只有約 30–45 位玩家，所以一份 = 每級 --per-rank 題，不是正式的 40 題）。

  交叉驗證（平常看這個）：第 0–3 折輪流當 dev，其他三折訓練合併器；每折出 --sets 份。
  保留集（--holdout，最後確認才跑）：第 0–3 折訓練，第 4 折出 --sets 份。
  --predict：第 0–4 折全部訓練，對正式測試出提交檔。

每題特徵（把該題所有盤的手合在一起算）：
  e1    各 profile 的平均 log p（整盤 + 3 個階段），減掉 12 個 profile 的平均（扣掉「這幾盤本來就好猜 / 難猜」）；
        各 profile 的第一選擇吻合率（同樣去平均）；平均 log p 本身、log(盤數)
  habit rank_habits 的每盤分數（9 組 × 10 級）取平均（要 work2/game_ll.npz；只有習慣統計有算到的盤才有）
"""
import argparse
import math
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import safe_npz
from rank_eval import SIZES, expected_choice, official

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
TOL = 1e-4   # LogisticRegression 收斂門檻，main 依 --tol 改
NCOL = 62  # e1 特徵裡 log(盤數) 的位置（12 + 36 + 12 + 2）


# ---------- 每盤 → 每題特徵 ----------
def e1_query_feats(z, idx):
    """idx: 這題的盤（e1 陣列的索引）。"""
    s = z["sums"][idx].sum(0)                  # [P, 3]
    c = z["cnts"][idx].sum(0).astype(float)    # [3]
    t = z["top1"][idx].sum(0)                  # [P]
    tot = s.sum(1) / max(c.sum(), 1)           # [P]
    ph = np.where(c > 0, s / np.maximum(c, 1), tot[:, None])   # 某階段沒有手 → 用整盤
    top = t / max(c.sum(), 1)
    f = [tot - tot.mean(), (ph - ph.mean(0)).T.ravel(), top - top.mean(), [tot.mean(), top.mean(), math.log(len(idx)),
                                                                          math.log(max(c.sum(), 1) / len(idx))]]
    return np.concatenate([np.ravel(x) for x in f])


def e2_query_feats(e2, idx, who=0):
    """idx: e2 陣列的索引。e2 sums = 每手段位頭的 log-softmax 加總 [盤, 目標/對手, 3 階段, 10]；who 0 = 本人、1 = 對手。"""
    s = e2["sums"][idx, who].sum(0)                     # [3, 10]
    c = e2["cnts"][idx, who].sum(0).astype(float)       # [3]
    tot = s.sum(0) / max(c.sum(), 1)                     # [10]
    ph = np.where(c[:, None] > 0, s / np.maximum(c, 1)[:, None], tot[None, :])
    return np.concatenate([tot, ph.ravel(), [math.log(len(idx))]])


def se_query_feats(se, idx):
    """SE β（tools/se_agg.py）：sums[盤, (β, β², next_logp, weight), 3 段]、cnts[盤, 3]、qs[盤, 5]。"""
    s = se["sums"][idx].sum(0)                      # [4, 3]
    c = se["cnts"][idx].sum(0).astype(float)        # [3]
    nt = max(c.sum(), 1)
    tot = s.sum(1) / nt                              # [4]
    ph = np.where(c > 0, s[0] / np.maximum(c, 1), tot[0])
    g = se["sums"][idx, 0].sum(1) / np.maximum(se["cnts"][idx].sum(1), 1)   # 每盤平均 β
    sd_move = math.sqrt(max(tot[1] - tot[0] ** 2, 0))
    return np.concatenate([[tot[0], tot[2], tot[3], sd_move, g.std(), g.min(), g.max()], ph,
                           np.nanmean(se["qs"][idx], 0), [math.log(len(idx))]])


def se_opp_feats(se, idx):
    """對手的 SE β（要 --who all 算的檔）：整題對手平均 β、每盤對手平均的 SD、本人 − 對手。"""
    oc = se["opp_cnt"][idx].astype(float)
    if oc.sum() == 0:
        return np.zeros(3)
    o = se["opp_sums"][idx, 0].sum() / oc.sum()
    g = se["opp_sums"][idx, 0] / np.maximum(oc, 1)
    own = se["sums"][idx, 0].sum() / max(se["cnts"][idx].sum(), 1)
    return np.array([o, g[oc > 0].std(), own - o])


def se_ownlp_feats(se, idx):
    """本人的 SE 策略 log p（se_agg.py 的 own_lp；--who all 的檔才有）：整題平均、三段平均、每盤 5/10/25/50 分位的平均。"""
    assert "own_lp" in se, "SE 特徵檔沒有 own_lp：用新版 se_agg.py 重新彙整（要 --who all 的塊）"
    s = se["own_lp"][idx].sum(0).astype(np.float64)
    c = se["own_lp_cnt"][idx].sum(0).astype(np.float64)
    assert c.sum() > 0, "這題沒有本人的策略 log p"
    tot = s.sum() / c.sum()
    ph = np.where(c > 0, s / np.maximum(c, 1), tot)
    return np.concatenate([[tot], ph, np.nanmean(se["own_lp_q"][idx], 0)])


def sset_query_feats(s, idx):
    """SE 整題模型（tools/se_set.py export）：用每盤的 Σh、Σh²、對手 Σh 重組題目向量 → ρ → 10 級 log p（減平均）。
    算式跟 se_set.py 的 question_vec / head_np 一樣（那邊有跟 torch 前向核對）。"""
    from scipy.special import erf
    co = s["c_own"][idx]
    assert co.sum() > 0, "這題沒有本人的手"
    c1 = max(co.sum(), 1)
    mo = s["s_own"][idx].astype(np.float64).sum(0) / c1
    vo = np.maximum(s["q_own"][idx].astype(np.float64).sum(0) / c1 - mo * mo, 0)
    if "s_opp" in s:   # se_set.py：[本人平均, 本人標準差, 對手平均, log n]
        c2 = max(s["c_opp"][idx].sum(), 1)
        z = np.concatenate([mo, np.sqrt(vo + 1e-6), s["s_opp"][idx].astype(np.float64).sum(0) / c2, [math.log(len(idx))]])
    else:              # e2q_rank.py：[本人平均, 本人標準差, log n]
        z = np.concatenate([mo, np.sqrt(vo + 1e-6), [math.log(len(idx))]])
    x = s["rho1_w"] @ z + s["rho1_b"]
    x = 0.5 * x * (1 + erf(x / math.sqrt(2)))
    lg = s["rho2_w"] @ x + s["rho2_b"]
    lp = lg - lg.max() - np.log(np.exp(lg - lg.max()).sum())
    return lp - lp.mean()


def e5_query_feats(d, idx):
    """E5（e5_rank.py）：每盤 Σh / 手數 = 各盤平均 → [平均, 標準差, log 盤數, log 平均手數] → ρ → 10 級 log p（減平均）。
    算式跟 e5_rank.rho_np / question() 一樣（匯出時已核對 5e-7）。"""
    from scipy.special import erf
    c = d["cnt"][idx]
    ok = c > 0
    assert ok.any(), "這題沒有 E5 的手"
    gm = d["hsum"][idx][ok].astype(np.float64) / c[ok, None]
    z = np.concatenate([gm.mean(0), np.sqrt(gm.var(0) + 1e-6), [math.log(len(gm)), math.log(float(c[ok].mean()))]])
    a = d["w1"] @ z + d["b1"]
    a = 0.5 * a * (1 + erf(a / math.sqrt(2)))
    lg = d["w2"] @ a + d["b2"]
    lp = lg - lg.max() - np.log(np.exp(lg - lg.max()).sum())
    return lp - lp.mean()


def e5m_query_feats(d, idx):
    """E5 的每手段位頭：整題每手 log p 的平均（減平均）。"""
    m = d["msum"][idx].astype(np.float64).sum(0) / max(int(d["cnt"][idx].sum()), 1)
    return m - m.mean()


def xg_feats(z, e2, idx, p2):
    """跨盤特徵（每盤等權；2026/11/12 審查建議）：
    E2：每盤「平均每手 log p」→ softmax → 期望段位，取各盤的 平均 / 標準差 / 最小 / 最大；
    E1：每盤平均 log p 最高的 profile 編號，取各盤的 平均 / 標準差。"""
    out = []
    if e2 is not None:
        s = e2["sums"][p2, 0].sum(1)                                   # [n, 10]
        c = np.maximum(e2["cnts"][p2, 0].sum(1), 1)[:, None]
        lp = s / c
        pg = np.exp(lp - lp.max(1, keepdims=True))
        pg /= pg.sum(1, keepdims=True)
        er = pg @ np.arange(10)
        out += [er.mean(), er.std(), er.min(), er.max()]
    gm = z["sums"][idx].sum(2) / np.maximum(z["cnts"][idx].sum(1), 1)[:, None]   # [n, P]
    am = gm.argmax(1).astype(float)
    out += [am.mean(), am.std()]
    return np.array(out)


def habit_query_feats(ll, idx):
    m = ll[idx].mean(0).ravel()
    return np.concatenate([m, m * math.log(len(idx))])


EXTRA_FOLD = 99   # E1MORE 的玩家：只進合併器訓練，永遠不出 dev / 保留集題目
PER_GAME = ("keys", "sums", "cnts", "top1", "kind", "qid", "player", "rank", "fold", "color")


class Data:
    def load_e2(self, path):
        """E2 特徵只算了 E1 主檔的盤（正式測試 + 2,000 位驗證玩家）；E1MORE 玩家參與了 E2 的訓練，不能用。"""
        e2 = safe_npz.load(path)
        z = self.z
        key = pd.Series(np.arange(len(e2["keys"])), index=e2["keys"])
        pos = key.reindex(z["keys"]).to_numpy()
        self.e2_pos = np.where(np.isnan(pos), -1, pos).astype(int)
        main = z["fold"] != EXTRA_FOLD
        miss = int((self.e2_pos[main] < 0).sum())
        assert miss == 0, f"E2 少了 {miss} 盤 E1 主檔的盤"
        ok = self.e2_pos[main]
        for k in ("player", "rank", "color", "qid"):
            assert (np.asarray(e2[k])[ok] == np.asarray(z[k])[main]).all(), f"E2 的 {k} 跟 E1 對不上"
        assert (e2["cnts"][ok, 0].sum(1) == z["cnts"][main].sum(1)).all(), "E2 的手數跟 E1 對不上"
        self.e2 = e2
        print(f"E2 特徵：{len(e2['keys']):,} 盤，全部對得上 E1（玩家 / 段位 / 執色 / 手數）")

    def load_e3(self, path):
        """E3（e3_gen.py）：格式跟 e1_features 一樣（sums[盤, 10 段位, 3 段]、cnts、top1），只算了 E1 主檔的盤。"""
        e3 = safe_npz.load(path)
        z = self.z
        key = pd.Series(np.arange(len(e3["keys"])), index=e3["keys"])
        pos = key.reindex(z["keys"]).to_numpy()
        self.e3_pos = np.where(np.isnan(pos), -1, pos).astype(int)
        main = z["fold"] != EXTRA_FOLD
        miss = int((self.e3_pos[main] < 0).sum())
        assert miss == 0, f"E3 少了 {miss} 盤 E1 主檔的盤"
        ok = self.e3_pos[main]
        for k in ("player", "rank", "color", "qid"):
            assert (np.asarray(e3[k])[ok] == np.asarray(z[k])[main]).all(), f"E3 的 {k} 跟 E1 對不上"
        assert (e3["cnts"][ok] == z["cnts"][main]).all(), "E3 的手數跟 E1 對不上"
        self.e3 = e3
        print(f"E3 特徵：{len(e3['keys']):,} 盤（{len(e3['profiles'])} 個段位），全部對得上 E1（玩家 / 段位 / 執色 / 每段手數）")

    def load_se(self, paths):
        """SE β（se_agg.py）：一個檔對一個 E1 特徵檔（主檔 + 各個 --extra，同樣順序），列跟 E1 一一對應。"""
        parts = [safe_npz.load(p) for p in paths]
        keys = np.concatenate([p["keys"] for p in parts])
        assert len(keys) == len(self.z["keys"]) and (keys == self.z["keys"]).all(), "SE 檔的盤跟 E1（含 --extra）對不上"
        ks = ["sums", "cnts", "qs", "opp_sums", "opp_cnt"]
        if all("own_lp" in p.files if hasattr(p, "files") else "own_lp" in p for p in parts):
            ks += ["own_lp", "own_lp_cnt", "own_lp_q"]
        self.se = {k: np.concatenate([p[k] for p in parts]) for k in ks}
        have = self.se["cnts"].sum(1) > 0
        print(f"SE 特徵：{have.sum():,} / {len(have):,} 盤有算到")
        self.se_have = have

    def load_sset(self, path, name="sset"):
        """整題模型的每盤和：se_set.py export（sset）或 e2q_rank.py export（e2q / e2qh）。只有 E1 主檔的盤；
        兩者的訓練都含 E1MORE 玩家 → 不能配 --extra。存到 self.setq[name]。"""
        s = safe_npz.load(path)
        z = self.z
        key = pd.Series(np.arange(len(s["keys"])), index=s["keys"])
        pos = key.reindex(z["keys"]).to_numpy()
        assert not np.isnan(pos).any(), f"{name} 少了 {int(np.isnan(pos).sum())} 盤"
        pos = pos.astype(int)
        for k in ("player", "color"):   # e2q 的檔有存，逐盤核對
            if k in s:
                assert (np.asarray(s[k])[pos] == np.asarray(z[k])).all(), f"{name} 的 {k} 跟 E1 對不上"
        per_game = [k for k in ("s_own", "q_own", "s_opp", "c_own", "c_opp") if k in s]
        d = {k: np.asarray(s[k])[pos] for k in per_game}
        d.update({k: np.asarray(s[k], np.float64) for k in ("rho1_w", "rho1_b", "rho2_w", "rho2_b")})
        self.setq = getattr(self, "setq", {})
        self.setq[name] = d
        print(f"{name} 整題模型：{len(pos):,} 盤（第 {int(s['step'])} 步；本人手數 0 的盤 {int((d['c_own'] == 0).sum())}）")

    def load_semb(self, path, k=16):
        """SE score 頭 256 維向量的每盤平均（本人的手，Linux GPU 伺服器 emb_sum.py）→ 全部盤做 PCA（不看標籤）取前 k 維。
        只有 E1 主檔的盤；不經任何段位訓練，所以理論上可配 --extra，但 E1MORE 沒抽向量 → 目前不配。"""
        s = safe_npz.load(path)
        key = pd.Series(np.arange(len(s["keys"])), index=s["keys"])
        pos = key.reindex(self.z["keys"]).to_numpy()
        assert not np.isnan(pos).any(), f"semb 少了 {int(np.isnan(pos).sum())} 盤"
        x = np.asarray(s["s"], np.float64)[pos.astype(int)] / np.asarray(s["c"])[pos.astype(int), None]
        x -= x.mean(0)
        u, sv, vt = np.linalg.svd(x, full_matrices=False)
        self.semb = x @ vt[:k].T
        print(f"SE 256 維 PCA：前 {k} 維解釋 {(sv[:k] ** 2).sum() / (sv ** 2).sum():.1%} 變異")

    def load_e5(self, path):
        """E5 端到端整題模型（e5_rank.py infer）：只有 E1 主檔的盤；訓練含 E1MORE 玩家 → 不能配 --extra。"""
        s = safe_npz.load(path)
        z = self.z
        key = pd.Series(np.arange(len(s["keys"])), index=s["keys"])
        pos = key.reindex(z["keys"]).to_numpy()
        assert not np.isnan(pos).any(), f"e5 少了 {int(np.isnan(pos).sum())} 盤"
        pos = pos.astype(int)
        for k in ("player", "color"):
            assert (np.asarray(s[k])[pos] == np.asarray(z[k])).all(), f"e5 的 {k} 跟 E1 對不上"
        d = {k: np.asarray(s[k])[pos] for k in ("hsum", "msum", "cnt")}
        d.update({k: np.asarray(s[k], np.float64) for k in ("w1", "b1", "w2", "b2")})
        self.e5 = d
        print(f"E5：{len(pos):,} 盤（best 第 {int(s['best_step'])} 步、監看 NLL {float(s['best_nll']):.4f}；手數 0 的盤 {int((d['cnt'] == 0).sum())}）")

    def load_e6(self, paths):
        """E6 強網路每手失誤（e6_agg.py）：一個檔對一個 E1 特徵檔（主檔 + 各個 --extra）；不用標籤 → 可配 --extra。"""
        parts = [safe_npz.load(p) for p in paths]
        keys = np.concatenate([np.asarray(p["keys"]) for p in parts])
        pos = pd.Series(np.arange(len(keys)), index=keys).reindex(self.z["keys"]).to_numpy()
        assert not np.isnan(pos).any(), f"e6 少了 {int(np.isnan(pos).sum())} 盤（--extra 要給對應的 E6 檔）"
        f = np.concatenate([np.asarray(p["feat"], np.float64) for p in parts])[pos.astype(int)]
        bad = np.isnan(f).any(1)
        f[bad] = np.nanmean(f, 0)
        self.e6 = f
        print(f"E6：{f.shape[1]} 維、{len(f):,} 盤（失敗補平均 {int(bad.sum())} 盤）")

    def load_oid(self, paths, name="oid"):
        """對手段位（opp_rank.py / oid2.py；oidr = oid2.py --reverse）：每盤的「對手是誰」後驗 → 10 級分布。
        一個檔對一個 E1 特徵檔；不用本人標籤 → 可配 --extra。存到 self.oids[name]。"""
        parts = [safe_npz.load(p) for p in paths]
        keys = np.concatenate([np.asarray(p["keys"]) for p in parts])
        pos = pd.Series(np.arange(len(keys)), index=keys).reindex(self.z["keys"]).to_numpy()
        assert not np.isnan(pos).any(), f"{name} 少了 {int(np.isnan(pos).sum())} 盤"
        self.oids = getattr(self, "oids", {})
        self.oids[name] = np.concatenate([np.asarray(p["post"], np.float64) for p in parts])[pos.astype(int)]
        self.oid_pmax = getattr(self, "oid_pmax", {})
        if all("pmax" in p for p in parts):   # 認人信心（oid2.py 11/15 之後的檔）
            self.oid_pmax[name] = np.concatenate([np.asarray(p["pmax"], np.float64) for p in parts])[pos.astype(int)]
        print(f"{name}：{len(pos):,} 盤、溫度 {list(parts[0]['temps'])}")

    def load_meta(self, paths):
        """對局資訊（game_meta.py）：一個檔對一個 E1 特徵檔（主檔 + 各個 --extra，同樣順序）。"""
        parts = [safe_npz.load(p) for p in paths]
        keys = np.concatenate([p["keys"] for p in parts])
        assert len(keys) == len(self.z["keys"]) and (keys == self.z["keys"]).all(), "meta 檔的盤跟 E1（含 --extra）對不上"
        self.meta = np.concatenate([p["feats"] for p in parts])
        print(f"對局資訊：{self.meta.shape[1]} 維（{', '.join(parts[0]['names'])}）")

    def __init__(self, e1_path, habit_path=None, extra=(), low_idx=()):
        """low_idx：--extra 裡哪幾個檔是低活躍玩家（lowact_pick.py）：保留自己的 md5 折、標 low，
        預設不進訓練（--lowact-train 才進），另外出「低活躍題」量分數。"""
        z = dict(safe_npz.load(e1_path))
        n0 = len(z["keys"])
        z["low"] = np.zeros(n0, bool)
        for j, p in enumerate(extra):
            x = safe_npz.load(p)
            assert list(x["profiles"]) == list(z["profiles"]) and str(x["source"]) == str(z["source"]), f"{p} 的 profile / 來源不同"
            assert (x["kind"] == "val").all(), f"{p} 裡有測試盤"
            dup = set(x["player"]) & set(z["player"][z["kind"] == "val"])
            assert not dup, f"{p} 跟主檔有 {len(dup)} 位重複玩家"
            fold = x["fold"].astype(int) if j in low_idx else np.full(len(x["keys"]), EXTRA_FOLD)
            for k in PER_GAME:
                z[k] = np.concatenate([z[k], fold if k == "fold" else x[k]])
            z["low"] = np.concatenate([z["low"], np.full(len(x["keys"]), j in low_idx)])
        self.z = z
        self.val = np.where(z["kind"] == "val")[0]
        self.test = np.where(z["kind"] == "test")[0]
        df = pd.DataFrame({"i": self.val, "player": z["player"][self.val], "rank": z["rank"][self.val],
                           "fold": z["fold"][self.val].astype(int), "low": z["low"][self.val]})
        self.players = df.groupby("player").agg(rank=("rank", "first"), fold=("fold", "first"), low=("low", "first"),
                                                idx=("i", list))
        if extra:
            ne = int((self.players["fold"] == EXTRA_FOLD).sum())
            print(f"額外訓練玩家（只進合併器訓練）：{ne:,} 位、{len(z['keys']) - n0:,} 盤")
        self.habit = None
        if habit_path and extra:
            raise SystemExit("--habit 跟 --extra 不能一起用（額外玩家沒有習慣分數）")
        if habit_path:
            h = safe_npz.load(habit_path)
            key = pd.Series(np.arange(len(h["game"])), index=[f"{r}:{g}" for r, g in zip(h["rank"], h["game"])])
            pos = key.reindex(z["keys"]).to_numpy()
            self.habit_pos = np.where(np.isnan(pos), -1, pos).astype(int)    # e1 索引 → game_ll 列；-1 = 沒算到
            self.habit = h["ll"]
            cov = (self.habit_pos[self.val] >= 0).mean()
            ok = self.players["idx"].map(lambda v: int((self.habit_pos[v] >= 0).sum()))
            print(f"習慣分數涵蓋：驗證盤 {cov:.1%}；每位玩家有幾盤 = 中位數 {ok.median():.0f}、≥ 5 盤的玩家 {np.mean(ok >= 5):.1%}")
            tpath = os.path.join(os.path.dirname(habit_path), "test_ll.npz")
            t = safe_npz.load(tpath)
            assert (t["qid"] == z["qid"][self.test]).all() and (t["color"] == z["color"][self.test]).all(), "測試盤順序對不上"
            self.habit_test = t["ll"]

    def feats(self, queries, use, test=False):
        X = []
        for _, _, idx in queries:
            parts = []
            if "e1" in use:
                parts.append(e1_query_feats(self.z, idx))
            if "e2" in use or "e2o" in use:
                p = self.e2_pos[idx]
                assert (p >= 0).all(), "這題有盤沒有 E2 特徵（E1MORE 玩家不能配 e2）"
                if "e2" in use:
                    parts.append(e2_query_feats(self.e2, p))
                if "e2o" in use:
                    parts.append(e2_query_feats(self.e2, p, who=1))
            if "xg" in use:
                has_e2 = "e2" in use
                parts.append(xg_feats(self.z, self.e2 if has_e2 else None, idx, self.e2_pos[idx] if has_e2 else None))
            if "e3" in use:
                p = self.e3_pos[idx]
                assert (p >= 0).all(), "這題有盤沒有 E3 特徵（E1MORE 玩家不能配 e3）"
                parts.append(e1_query_feats(self.e3, p))
            if "meta" in use:
                parts.append(self.meta[idx].mean(0))
            if "e5" in use:
                parts.append(e5_query_feats(self.e5, idx))
            if "e5m" in use:
                parts.append(e5m_query_feats(self.e5, idx))
            if "e6" in use:
                parts.append(self.e6[idx].mean(0))
            for nm in ("oid", "oidr"):   # 每盤對手段位分布：平均（選的溫度）的 log、期望段位的平均與標準差
                if nm in use:
                    pg = self.oids[nm][idx, self.oid_t[nm]]
                    er = pg @ np.arange(10)
                    lp = np.log(np.clip(pg.mean(0), 1e-6, 1))
                    parts.append(np.concatenate([lp - lp.mean(), [er.mean(), er.std()]]))
            if "oidbo" in use:   # 對玩家配對偏移積分（oid_bayes.py --offset；第三輪行動 1）
                S = self.oids["oidbo"][idx].sum(0)                                  # [偏移 −2..+2, 10]
                lw = -0.5 * (np.arange(-2, 3) / self.oidbo_sigma) ** 2
                s = np.logaddexp.reduce(S + (lw - np.logaddexp.reduce(lw))[:, None], axis=0)
                parts.append(s - s.mean())
            if "oidba" in use:   # 第六輪審查 4：這一題高純度對手的段位一致 → 偏移 SD 用小的，否則用大的
                S = self.oids["oidbo"][idx].sum(0)
                p1 = self.oids["oid"][idx, 0]                                       # T=1 段位後驗
                pur = (p1[:, :-1] + p1[:, 1:]).max(1)
                hi = pur >= self.oidba_pur
                er = p1[hi] @ np.arange(10)
                sig = self.oidba_sig[0] if hi.sum() >= 2 and er.std() <= self.oidba_sd else self.oidba_sig[1]
                lw = -0.5 * (np.arange(-2, 3) / sig) ** 2
                s = np.logaddexp.reduce(S + (lw - np.logaddexp.reduce(lw))[:, None], axis=0)
                parts.append(s - s.mean())
            if "oidb" in use:   # 貝氏累加（oid_bayes.py）：每盤對「本人段位」的 ll 整題加總
                s = self.oids["oidb"][idx, self.oid_t["oidb"]].sum(0)
                parts.append(s - s.mean())
            if "oidbs" in use:   # 第八輪審查 N5：oidb 整題加總改成凹函數飽和 s / (1 + α·m)，m = Σ 認人第一名機率（T=2）
                s = self.oids["oidb"][idx, self.oid_t["oidb"]].sum(0)
                m = float(self.oid_pmax["oidpm"][idx, 2].sum())
                parts.append((s - s.mean()) / (1.0 + self.oidbs_a * m))
            if "oidq" in use:   # 第五輪（審查 1、3）：題目層級認人把握度 → 調 oidb 權重；認出的對手段位彼此是否一致
                cf = self.oid_pmax["oid"][idx, self.oid_t["oid"]]
                pg = self.oids["oid"][idx, self.oid_t["oid"]]
                hi = cf >= self.oidq_thr
                nh = np.log1p(hi.sum())
                s = self.oids["oidb"][idx, self.oid_t["oidb"]].sum(0)
                s = s - s.mean()
                er = pg[hi] @ np.arange(10)
                sd = er.std() if hi.sum() >= 2 else 0.0
                agree = float(hi.sum() >= 2 and sd <= 0.5)
                parts.append(np.concatenate([s * nh, s * agree, [nh, cf.max(), cf.mean(), sd, agree]]))
            if "oidg" in use:   # 信心加權：認人越確定的盤權重越大；另給最確定那盤的分布與信心
                pg = self.oids["oid"][idx, self.oid_t["oid"]]
                cf = self.oid_pmax["oid"][idx, self.oid_t["oid"]]
                w = cf ** 2 + 1e-6
                lw = np.log(np.clip((w[:, None] * pg).sum(0) / w.sum(), 1e-6, 1))
                j = int(cf.argmax())
                lb = np.log(np.clip(pg[j], 1e-6, 1))
                parts.append(np.concatenate([lw - lw.mean(), (lb - lb.mean()) * cf[j], [cf.max(), cf.mean(), (cf > 0.5).mean()]]))
            if "oidm" in use:   # 第七輪審查 A：同一盤「認出的對手段位」×「本人 − 對手 SE β」，依認人把握度加權
                pg = self.oids["oid"][idx, 0]                       # T=1 對手段位後驗
                cf = self.oid_pmax["oid"][idx, 0]
                er = pg @ np.arange(10)
                oc = self.se["opp_cnt"][idx].astype(float)
                own = self.se["sums"][idx, 0].sum(1) / np.maximum(self.se["cnts"][idx].sum(1), 1)
                opp = self.se["opp_sums"][idx, 0] / np.maximum(oc, 1)
                d = np.where(oc > 0, own - opp, 0.0)
                w = cf ** 2 * (oc > 0) + 1e-6
                mw = lambda v: float((w * v).sum() / w.sum())  # noqa: E731
                hi = (cf >= 0.5) & (oc > 0)
                est = er + d
                parts.append(np.array([math.log1p(w.sum()), mw(er), mw(d), mw(est),
                                       math.sqrt(max(mw(est ** 2) - mw(est) ** 2, 0)), hi.mean(),
                                       est[hi].mean() if hi.any() else 0.0, d[hi].mean() if hi.any() else 0.0]))
            if "oidw" in use:   # 第七輪審查：對手段位 × 勝負代理 → 表現等級分（每個候選段位 r 的 log 似然）
                pg = self.oids["oid"][idx, 0]                       # [g, 10] 對手段位後驗（T=1）
                cf = self.oid_pmax["oid"][idx, 0]
                mt = self.meta[idx]                                 # game_meta：4 = 最後一手是本人、7 = 終局子數差
                win = 0.5 * mt[:, 4] + 0.5 * (mt[:, 7] > 0)
                hdb = mt[:, 2]                                      # 讓先且本人執黑 = 本人是較弱的一方（約 1 級）
                r = np.arange(10)
                diff = r[None, :, None] - r[None, None, :] + hdb[:, None, None]   # [g, r, r'] 本人 r − 對手 r'（讓先補 1 級）
                k = self.oidw_k
                pw = 1 / (1 + np.exp(-k * diff))
                lik = win[:, None, None] * pw + (1 - win[:, None, None]) * (1 - pw)  # [g, r, r']
                lg = np.log(np.clip((lik * pg[:, None, :]).sum(2), 1e-9, 1))       # [g, r]
                w = cf[:, None]
                s = (w * lg).sum(0)
                parts.append(np.concatenate([s - s.mean(), [float(win.mean()), math.log1p(cf.sum())]]))
            if "se" in use:
                assert self.se_have[idx].all(), "這題有盤沒有 SE 特徵"
                parts.append(se_query_feats(self.se, idx))
            if "seopp" in use:
                parts.append(se_opp_feats(self.se, idx))
            for nm in ("sset", "e2q", "e2qh", "e2q2", "e2q2h"):
                if nm in use:
                    parts.append(sset_query_feats(self.setq[nm], idx))
            if "e2qx" in use:   # 交叉擬合：用「沒看過這位玩家」的那一半模型
                k = self.xf[idx]
                assert (k == k[0]).all(), "同一題的盤分到不同半"
                parts.append(sset_query_feats(self.setq[f"e2qx{int(k[0])}"], idx))
            if "selp" in use:
                parts.append(se_ownlp_feats(self.se, idx))
            if "semb" in use:
                parts.append(self.semb[idx].mean(0))
            if "habit" in use:
                if test:
                    parts.append(habit_query_feats(self.habit_test, idx - self.test[0]))
                else:
                    hp = self.habit_pos[idx]
                    parts.append(habit_query_feats(self.habit, hp))
            X.append(np.concatenate(parts))
        return np.array(X)


# ---------- 出題 ----------
def eval_set(players, rng, per_rank=40):
    """一份：每個等級 per_rank 題、每位玩家最多一題、盤數 5/10/15/20 輪流。"""
    out = []
    for ri, r in enumerate(RANKS):
        sub = players[players["rank"] == r]
        pick = rng.permutation(len(sub))[:per_rank]
        if len(pick) < per_rank:
            raise SystemExit(f"{r} 只有 {len(sub)} 位玩家")
        for k, j in enumerate(pick):
            idx = np.array(sub.iloc[j]["idx"])
            n = SIZES[k % len(SIZES)]
            out.append((sub.index[j], ri, rng.choice(idx, size=n, replace=False)))
    return out


def train_queries(players, rng, per_player, low_q=0):
    """low_q：低活躍玩家每個等級共出幾題（等級間平衡：該級低活躍玩家越少，每人出越多題）；盤數只用 ≤ 玩家盤數的。"""
    out = []
    nlow = players[players["low"]]["rank"].value_counts() if "low" in players else pd.Series(dtype=int)
    lrng = np.random.default_rng(777)   # 低活躍玩家用自己的亂數 → 一般玩家的訓練題跟基準完全一樣
    for pid, row in players.iterrows():
        idx = np.array(row["idx"])
        low = bool(row.get("low", False))
        g = lrng if low else rng
        k_n = max(1, int(round(low_q / nlow[row["rank"]]))) if low else per_player
        sizes = [s for s in SIZES if s <= len(idx)]
        for k in range(k_n):
            n = sizes[(k + int(g.integers(len(sizes)))) % len(sizes)]
            out.append((pid, RANKS.index(row["rank"]), g.choice(idx, size=n, replace=False)))
    return out


def low_set(players, rng):
    """低活躍題：dev 折的每位低活躍玩家出 1 題，盤數從 ≤ 自己盤數的 5 / 10 / 15 隨機挑。"""
    out = []
    for pid, row in players.iterrows():
        idx = np.array(row["idx"])
        sizes = [s for s in SIZES if s <= len(idx)]
        out.append((pid, RANKS.index(row["rank"]), rng.choice(idx, size=sizes[int(rng.integers(len(sizes)))], replace=False)))
    return out


def restrict_habit(data, players, need):
    """融合時：每位玩家只留習慣統計有算到的盤；少於 need 盤的玩家整個拿掉（跟只用 e1 比較時也用同一批）。"""
    p = players.copy()
    p["idx"] = p["idx"].map(lambda v: [i for i in v if data.habit_pos[i] >= 0])
    return p[p["idx"].map(len) >= need]


class Interact:
    """在標準化之後加上「特徵 × (log 盤數 − log 10)」：盤數越多，同樣的差距越可信。"""
    def __init__(self, on):
        self.on = on

    def fit(self, X):
        self.sc = StandardScaler().fit(X)
        self.col = None
        return self

    def transform(self, X):
        Z = self.sc.transform(X)
        if not self.on:
            return Z
        ln = X[:, [self.ncol]] - math.log(10)
        return np.hstack([Z, Z * ln])


class _Ident:
    def transform(self, X):
        return X


class PerN:
    """每個盤數（5/10/15/20，由 e1 特徵裡的 log 盤數判斷）各一個標準化 + LR（arXiv 2505.00279 的做法）。"""
    def __init__(self, C, ncol):
        self.C, self.ncol = C, ncol

    def _n(self, X):
        return np.rint(np.exp(X[:, self.ncol])).astype(int)

    def fit(self, X, y):
        n = self._n(X)
        self.m = {}
        for k in np.unique(n):
            s = n == k
            sc = StandardScaler().fit(X[s])
            self.m[k] = (sc, LogisticRegression(C=self.C, max_iter=5000, tol=TOL).fit(sc.transform(X[s]), y[s]))
        return self

    def predict_proba(self, X):
        n = self._n(X)
        P = np.zeros((len(X), len(RANKS)))
        for k in np.unique(n):
            s = n == k
            sc, clf = self.m[k] if k in self.m else self.m[min(self.m, key=lambda j: abs(j - k))]
            P[np.ix_(s, clf.classes_)] = clf.predict_proba(sc.transform(X[s]))
        return P


class ESLR:
    """多類別線性模型，但訓練目標是官方的期望得分：−mean log Σ_k P(k|x)·W[k, y]（W：同級 1、差 1 級 1/e、其他 0）
    + L2（尺度跟 sklearn 的 C 一樣：‖w‖² / (2·C·N)）。從一般 LR 的解開始，用 L-BFGS 繼續最佳化。
    （2026/11/12 審查建議：讓合併器的目標跟計分一致。）"""
    def __init__(self, C, mix=0.0):
        self.C, self.mix = C, mix   # mix：再加多少比例的一般交叉熵（0 = 純期望得分）

    def fit(self, X, y):
        from scipy.optimize import minimize
        lr = LogisticRegression(C=self.C, max_iter=5000, tol=TOL).fit(X, y)
        self.classes_ = lr.classes_
        K, D, N = len(self.classes_), X.shape[1], len(X)
        yi = np.searchsorted(self.classes_, y)
        r = np.asarray(self.classes_)
        dd = np.abs(r[:, None] - r[None, :])
        W = np.where(dd == 0, 1.0, np.where(dd == 1, 1 / math.e, 0.0))   # [k, y]
        Wy = W[:, yi].T                                                 # [N, K]
        Y1 = np.eye(K)[yi]
        lam = 1.0 / (self.C * N)

        def f(theta):
            B, b = theta[:K * D].reshape(K, D), theta[K * D:]
            Z = X @ B.T + b
            Z -= Z.max(1, keepdims=True)
            P = np.exp(Z)
            P /= P.sum(1, keepdims=True)
            s = (P * Wy).sum(1)
            loss = -np.log(s + 1e-12).mean()
            G = P - P * Wy / (s[:, None] + 1e-12)                       # d(−log s)/dZ
            if self.mix:
                loss = (1 - self.mix) * loss - self.mix * np.log((P * Y1).sum(1) + 1e-12).mean()
                G = (1 - self.mix) * G + self.mix * (P - Y1)
            G /= N
            loss += 0.5 * lam * (B ** 2).sum()
            gB = G.T @ X + lam * B
            return loss, np.concatenate([gB.ravel(), G.sum(0)])

        th0 = np.concatenate([lr.coef_.ravel(), lr.intercept_])
        res = minimize(f, th0, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
        self.B, self.b = res.x[:K * D].reshape(K, D), res.x[K * D:]
        return self

    def predict_proba(self, X):
        Z = X @ self.B.T + self.b
        Z -= Z.max(1, keepdims=True)
        P = np.exp(Z)
        return P / P.sum(1, keepdims=True)


class PairLR:
    """11/18（模型庫「相鄰兩級專家」pair01，11/16 在 v11 上 +0.0014 P 0.91）：一般 LR，
    前兩名是相鄰兩級 k / k+1 時，兩級的合計機率不變，內部比例 = 0.5 × LR 原比例 + 0.5 × 只用 k、k+1 兩級訓練的二元 LR（C 0.01）。"""
    def __init__(self, C, pair_C=0.01):
        self.C, self.pair_C = C, pair_C

    def fit(self, X, y):
        self.lr = LogisticRegression(C=self.C, max_iter=5000, tol=TOL).fit(X, y)
        self.classes_ = self.lr.classes_
        self.ex = {}
        for k in range(len(RANKS) - 1):
            s = (y == k) | (y == k + 1)
            if s.any() and len(np.unique(y[s])) == 2:
                self.ex[k] = LogisticRegression(C=self.pair_C, max_iter=5000, tol=TOL).fit(X[s], (y[s] == k + 1).astype(int))
        return self

    def predict_proba(self, X):
        P = np.zeros((len(X), len(RANKS)))
        P[:, self.classes_] = self.lr.predict_proba(X)
        Q = P.copy()
        top2 = np.argsort(-P, axis=1)[:, :2]
        a = top2.min(1)
        adj = np.abs(top2[:, 0] - top2[:, 1]) == 1
        for k, e in self.ex.items():
            r = np.where(adj & (a == k))[0]
            if len(r) == 0:
                continue
            s = P[r, k] + P[r, k + 1]
            pk = s * (0.5 * P[r, k] / s + 0.5 * (1 - e.predict_proba(X[r])[:, 1]))
            Q[r, k], Q[r, k + 1] = pk, s - pk
        return Q[:, self.classes_]


def fit(X, y, C, model="lr", interact=False, ncol=None):
    if model == "pair":
        sc = Interact(interact).fit(X)
        sc.ncol = ncol
        return sc, PairLR(C).fit(sc.transform(X), y)
    if model == "pern":
        return _Ident(), PerN(C, ncol).fit(X, y)
    if model in ("es", "esmix"):
        sc = Interact(interact).fit(X)
        sc.ncol = ncol
        return sc, ESLR(C, 0.5 if model == "esmix" else 0.0).fit(sc.transform(X), y)
    sc = Interact(interact).fit(X)
    sc.ncol = ncol
    if model == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                             early_stopping=False, random_state=0)
    else:
        clf = LogisticRegression(C=C, max_iter=5000, tol=TOL)
    clf.fit(sc.transform(X), y)
    return sc, clf


def report(name, pred, y, n):
    s = official(pred, y)
    d = np.abs(pred - y)
    bs = "  ".join(f"{k}盤 {s[n == k].mean():.4f}" for k in SIZES)
    return f"{name:<14} 分數 {s.mean():.4f}  完全正確 {np.mean(d == 0):.3f}  差1級 {np.mean(d == 1):.3f}  | {bs}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1", default="results/e1_features.npz")
    ap.add_argument("--habit", help="work2/game_ll.npz（要融合習慣分數時給）")
    ap.add_argument("--feats", default="e1", help="e1 / habit / e1,habit")
    ap.add_argument("--same-players", action="store_true", help="只用習慣統計涵蓋 20 盤的玩家（e1 跟融合公平比較）")
    ap.add_argument("--per-player", type=int, default=40)
    ap.add_argument("--sets", type=int, default=5)
    ap.add_argument("--per-rank", type=int, default=25, help="一份每個等級幾題（每折每級只有約 30–45 位玩家）")
    ap.add_argument("--C", type=float, default=0.1)
    ap.add_argument("--tol", type=float, default=1e-4)   # 11/22：LogisticRegression 收斂門檻（預設同 sklearn）
    ap.add_argument("--model", default="lr", choices=["lr", "hgb", "pern", "es", "esmix", "pair"],
                    help="es：訓練目標 = 官方期望得分；esmix：期望得分與交叉熵各半")
    ap.add_argument("--interact", action="store_true", help="加上 特徵 × log(盤數)（要有 e1 特徵）")
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--rot5", action="store_true", help="5 折輪替：每折輪流當 dev、其他 4 折訓練（第六輪的採用檢定）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra", default="", help="逗號分隔：額外玩家的特徵檔（例如 results/e1more_features.npz），只進合併器訓練")
    ap.add_argument("--max-extra", type=int, default=0, help="每個等級最多用幾位額外玩家（0 = 全部；做學習曲線用）")
    ap.add_argument("--lowact", type=int, default=-1, help="--extra 的第幾個檔（0 起算）是低活躍玩家（lowact_pick.py）：保留自己的折、另出低活躍題")
    ap.add_argument("--lowact-train", type=int, default=0, help="低活躍玩家每個等級進訓練幾題（0 = 不進訓練，當基準）")
    ap.add_argument("--train-frac", type=float, default=1.0, help="合併器訓練玩家每級只取這個比例（學習曲線用）")
    ap.add_argument("--e2", help="results/e2_features.npz（--feats 裡有 e2 時要給）")
    ap.add_argument("--e3", help="results/e3_features.npz（--feats 裡有 e3 時要給）")
    ap.add_argument("--oidbs-pm", default="results/oidnn/nnu70LM5_mix70_e1.npz",
                    help="oidbs 用的認人後驗檔（要有 pmax），主檔 + 各個 --extra 依序")
    ap.add_argument("--oidbs-a", type=float, default=0.5, help="oidbs 的飽和係數 α")
    ap.add_argument("--meta", help="逗號分隔：對局資訊特徵檔（game_meta.py），主檔 + 各個 --extra 依序")
    ap.add_argument("--se", help="逗號分隔：SE β 特徵檔（se_agg.py），主檔 + 各個 --extra 依序（--feats 裡有 se 時要給）")
    ap.add_argument("--semb", help="SE 256 維每盤和（emb_sum.py；預設 results/semb_e1_sum.npz）")
    ap.add_argument("--semb-k", type=int, default=16, help="semb 的 PCA 維數")
    ap.add_argument("--e2q", help="E2Q（E2 骨幹的整題聚合器，e2q_rank.py）每盤和，例如 results/e2q_e2_features.npz")
    ap.add_argument("--e2qh", help="E2Q（原本 Human SL 骨幹的整題聚合器）每盤和，例如 results/e2q_h_features.npz")
    ap.add_argument("--e2q2", help="E2Q v2（正則化，E2 骨幹）：results/e2q_v2_e2_features.npz")
    ap.add_argument("--e2q2h", help="E2Q v2（正則化，Human SL 骨幹）：results/e2q_v2_h_features.npz")
    ap.add_argument("--e2qx", help="E2Q v2 交叉擬合兩半（Human SL 骨幹，含 E1MORE 盤，可配 --extra）：k0 檔,k1 檔")
    ap.add_argument("--sset", help="SE 整題模型每盤和（se_set.py export，例如 results/sset1_e1.npz；--feats 裡有 sset 時要給）")
    ap.add_argument("--e5", default="results/e5_features.npz", help="E5 端到端整題模型（e5_rank.py）")
    ap.add_argument("--e6", default="results/e6_e1_features.npz", help="逗號分隔：E6 強網路失誤（e6_agg.py），主檔 + 各個 --extra 依序")
    ap.add_argument("--oid", default="results/oid_e1_features.npz", help="逗號分隔：對手段位（opp_rank.py），主檔 + 各個 --extra 依序")
    ap.add_argument("--oidw-k", type=float, default=0.8, help="oidw：每差 1 級的勝率 logit 斜率")
    ap.add_argument("--oidq-thr", type=float, default=0.9, help="oidq：每盤第一名機率 ≥ 這個值算「認出」")
    ap.add_argument("--oid-t", type=int, default=1, help="oid 用第幾個溫度（opp_rank.py：1,2,4；oid2.py：1,2,4,8,16）")
    ap.add_argument("--oidr", default="results/oidr_e1_features.npz", help="逗號分隔：反查（oid2.py --reverse）")
    ap.add_argument("--oidr-t", type=int, default=2)
    ap.add_argument("--oidb", help="逗號分隔：OID 貝氏累加（oid_bayes.py），主檔 + 各個 --extra 依序")
    ap.add_argument("--oidbo", help="逗號分隔：oid_bayes.py --offset 的檔（主檔 + 各個 --extra 依序）；--feats oidbo")
    ap.add_argument("--oidbo-sigma", type=float, default=0.45, help="玩家配對偏移的 SD（級）")
    ap.add_argument("--oidba-sig", default="0.3,0.6", help="oidba：對手一致 / 不一致時的偏移 SD")
    ap.add_argument("--oidba-pur", type=float, default=0.9, help="oidba：T=1 相鄰兩級質量 ≥ 這個值算高純度盤")
    ap.add_argument("--oidba-sd", type=float, default=0.5, help="oidba：高純度盤期望段位 SD ≤ 這個值算一致")
    ap.add_argument("--oidb-t", type=int, default=1, help="oidb 用第幾個 ρ（0, 0.25, 0.5, 0.75, 0.9）")
    ap.add_argument("--save", help="dev 逐題預測存 csv（含 10 級機率 p0–p9，給 fuse_preds.py 用）")
    ap.add_argument("--predict", help="出正式測試提交檔，例如 submissions/e1.csv")
    args = ap.parse_args()
    global TOL
    TOL = args.tol
    use = args.feats.split(",")
    if args.interact and use[0] != "e1":
        raise SystemExit("--interact 需要 e1 放第一個")
    data = Data(args.e1, args.habit, [p for p in args.extra.split(",") if p], low_idx=(args.lowact,) if args.lowact >= 0 else ())
    if "e2" in use or "e2o" in use:
        if "e2o" in use and not (args.e2 or "").endswith("_opp.npz"):
            raise SystemExit("e2o（對手的手）要給 --e2 results/e2_features_opp.npz")
        if not args.e2:
            raise SystemExit("--feats 有 e2 要給 --e2")
        if args.extra:
            raise SystemExit("e2 不能配 --extra（E1MORE 玩家參與了 E2 訓練）；要合併請用 fuse_preds.py 做晚期融合")
        data.load_e2(args.e2)
    if "e3" in use:
        if not args.e3:
            raise SystemExit("--feats 有 e3 要給 --e3")
        if args.extra:
            raise SystemExit("e3 不能配 --extra（E1MORE 玩家參與了 E3 訓練）；要合併請用 fuse_preds.py 做晚期融合")
        data.load_e3(args.e3)
    if "e5" in use or "e5m" in use:
        if args.extra:
            raise SystemExit("e5 不能配 --extra（E1MORE 玩家參與了 E5 訓練）；要合併請用晚期融合")
        data.load_e5(args.e5)
    if "e6" in use:
        data.load_e6(args.e6.split(","))
    data.oid_t = {"oid": args.oid_t, "oidr": args.oidr_t, "oidb": args.oidb_t}
    data.oidq_thr = args.oidq_thr
    if "oidb" in use or "oidbs" in use:
        data.load_oid(args.oidb.split(","), "oidb")
    if "oidbs" in use:
        data.load_oid(args.oidbs_pm.split(","), "oidpm")
        data.oidbs_a = args.oidbs_a
    if "oidbo" in use or "oidba" in use:
        data.load_oid(args.oidbo.split(","), "oidbo")
        data.oidbo_sigma = args.oidbo_sigma
        data.oidba_sig = [float(x) for x in args.oidba_sig.split(",")]
        data.oidba_pur, data.oidba_sd = args.oidba_pur, args.oidba_sd
    data.oidw_k = args.oidw_k
    if "oid" in use or "oidg" in use or "oidq" in use or "oidba" in use or "oidm" in use or "oidw" in use:
        data.load_oid(args.oid.split(","), "oid")
    if "oidr" in use:
        data.load_oid(args.oidr.split(","), "oidr")
    if "meta" in use:
        if not args.meta:
            raise SystemExit("--feats 有 meta 要給 --meta")
        data.load_meta(args.meta.split(","))
    if "semb" in use:
        if args.extra:
            raise SystemExit("semb 目前只有 E1 主檔的盤，不能配 --extra")
        data.load_semb(args.semb or "results/semb_e1_sum.npz", args.semb_k)
    if "e2qx" in use:
        # E2Q v2 兩半交叉擬合（e2q_rank.py all2）：每位玩家用 xfold(玩家) 那一半（沒訓練過他）；正式測試沒有玩家 → 用題號分半。
        # E1MORE 玩家也有乾淨的特徵 → 可以配 --extra。
        import hashlib
        paths = (args.e2qx or "").split(",")
        if len(paths) != 2:
            raise SystemExit("--e2qx 要給兩個檔：results/e2q_x_h_k0_features.npz,results/e2q_x_h_k1_features.npz")
        for k, p in enumerate(paths):
            data.load_sset(p, f"e2qx{k}")
        who = np.where(np.asarray(data.z["player"]) != "", np.asarray(data.z["player"]), np.asarray(data.z["qid"]))
        data.xf = np.array([int(hashlib.md5(("e2q:" + str(w)).encode()).hexdigest(), 16) % 2 for w in who])
        print(f"e2qx 分半：0 半 {(data.xf == 0).sum():,} 盤、1 半 {(data.xf == 1).sum():,} 盤")
    for nm, path in (("e2q", args.e2q), ("e2qh", args.e2qh), ("e2q2", args.e2q2), ("e2q2h", args.e2q2h)):
        if nm in use:
            if not path:
                raise SystemExit(f"--feats 有 {nm} 要給 --{nm}")
            if args.extra:
                raise SystemExit(f"{nm} 不能配 --extra（E1MORE 玩家參與了 E2 / 聚合器的訓練）；要合併請用晚期融合")
            data.load_sset(path, nm)
    if "sset" in use:
        if not args.sset:
            raise SystemExit("--feats 有 sset 要給 --sset")
        if args.extra:
            raise SystemExit("sset 不能配 --extra（E1MORE 玩家參與了整題模型的訓練）；要合併請用晚期融合")
        data.load_sset(args.sset)
    if {"se", "seopp", "selp"} & set(use):
        if not args.se:
            raise SystemExit("--feats 有 se / seopp / selp 要給 --se")
        data.load_se(args.se.split(","))
    players = data.players
    if args.max_extra:
        ex = players[players["fold"] == EXTRA_FOLD]
        keep = ex.groupby("rank", group_keys=False).apply(lambda g: g.iloc[:args.max_extra]).index
        players = players[(players["fold"] != EXTRA_FOLD) | players.index.isin(keep)]
        print(f"額外玩家每級最多 {args.max_extra} 位 → 用 {int((players['fold'] == EXTRA_FOLD).sum())} 位")
    in_train = lambda folds: players[players["fold"].isin(list(folds) + [EXTRA_FOLD]) & (~players["low"] | (args.lowact_train > 0))]  # noqa: E731
    lowp = players[players["low"]]
    if len(lowp):
        print(f"低活躍玩家：{len(lowp):,} 位（各等級 {lowp['rank'].value_counts().reindex(RANKS, fill_value=0).tolist()}）；"
              f"{'每級 ' + str(args.lowact_train) + ' 題進訓練' if args.lowact_train else '不進訓練'}")
    if args.train_frac < 1:
        if args.predict or args.extra:
            raise SystemExit("--train-frac 只給交叉驗證 / 保留集的學習曲線用（不配 --predict / --extra）")
        _full = in_train
        def in_train(folds):
            p = _full(folds)
            keep = [i for _, g in p.groupby("rank") for i in g.sample(frac=args.train_frac, random_state=args.seed).index]
            return p.loc[sorted(keep)]
        print(f"合併器訓練玩家：每級只取 {args.train_frac:.0%}（學習曲線）")
    if "habit" in use or args.same_players:
        players = restrict_habit(data, players, 20)
        print(f"只用習慣統計涵蓋全部 20 盤的玩家：{len(players)} 位；各等級 {players['rank'].value_counts().reindex(RANKS).tolist()}")
    rng = np.random.default_rng(args.seed)

    if args.predict:
        trq = train_queries(in_train(range(5)), rng, args.per_player, args.lowact_train)
        sc, clf = fit(data.feats(trq, use), np.array([r for _, r, _ in trq]), args.C, args.model, args.interact, NCOL)
        z = data.z
        qids = list(dict.fromkeys(z["qid"][data.test]))
        pos = {q: [] for q in qids}
        for i in data.test:
            pos[z["qid"][i]].append(i)
        tq = [(q, -1, np.array(pos[q])) for q in qids]
        P = clf.predict_proba(sc.transform(data.feats(tq, use, test=True)))
        pred = expected_choice(P)
        os.makedirs(os.path.dirname(args.predict) or ".", exist_ok=True)
        sub = pd.DataFrame({"question_id": qids, "pred_rank": [RANKS[i] for i in pred]})
        sub.to_csv(args.predict, index=False, lineterminator="\n")
        np.savez(os.path.splitext(args.predict)[0] + "_proba.npz", question_ids=np.array(qids), proba=P)
        print(f"合併器訓練 {len(trq):,} 題（全部 5 折）→ 提交檔 {args.predict}（{len(sub)} 列）")
        for pre in ("pub_", "priv_"):
            m = sub["question_id"].str.startswith(pre)
            print(f"  {pre} 預測分布：", sub[m]["pred_rank"].value_counts().reindex(RANKS, fill_value=0).to_dict())
        return

    if args.rot5:   # 第六輪：5 折輪替，每折都用其他 4 折訓練（條件接近正式提交）
        plan = [(f, [g for g in range(5) if g != f]) for f in range(5)]
    else:
        plan = [(4, [0, 1, 2, 3])] if args.holdout else [(f, [g for g in range(4) if g != f]) for f in range(4)]
    agg = {"argmax": [], "期望得分": []}
    per_set = []
    rows = []
    low_rows = []
    for dev_fold, tr_folds in plan:
        trq = train_queries(in_train(tr_folds), rng, args.per_player, args.lowact_train)
        sc, clf = fit(data.feats(trq, use), np.array([r for _, r, _ in trq]), args.C, args.model, args.interact, NCOL)
        if len(lowp):
            for s in range(args.sets):
                q = low_set(lowp[lowp["fold"] == dev_fold], np.random.default_rng(5000 + 1000 * dev_fold + s))
                P = clf.predict_proba(sc.transform(data.feats(q, use)))
                for (pid, yy, ii), pe, pr in zip(q, expected_choice(P), P):
                    low_rows.append(dict(fold=dev_fold, set=s, player=pid, n=len(ii), true=yy, pred_exp=pe, pred_arg=int(pr.argmax()),
                                         **{f"p{k}": v for k, v in enumerate(pr)}))
        for s in range(args.sets):
            q = eval_set(players[(players["fold"] == dev_fold) & ~players["low"]], np.random.default_rng(1000 * dev_fold + s), per_rank=args.per_rank)
            y = np.array([r for _, r, _ in q])
            n = np.array([len(i) for _, _, i in q])
            P = clf.predict_proba(sc.transform(data.feats(q, use)))
            pa, pe = P.argmax(1), expected_choice(P)
            agg["argmax"].append((pa, y, n))
            agg["期望得分"].append((pe, y, n))
            per_set.append(official(pe, y).mean())
            for (pid, _, _), yy, nn, a, b, pr in zip(q, y, n, pe, pa, P):
                rows.append(dict(fold=dev_fold, set=s, player=pid, n=nn, true=yy, pred_exp=a, pred_arg=b,
                                 **{f"p{k}": v for k, v in enumerate(pr)}))
        print(f"[{'holdout' if args.holdout else 'dev'} 折 {dev_fold}] 訓練 {len(trq):,} 題  " +
              report("期望得分", *[np.concatenate(v) for v in zip(*agg["期望得分"][-args.sets:])]))
    print()
    for k, lst in agg.items():
        p, y, n = [np.concatenate(v) for v in zip(*lst)]
        print(report(k, p, y, n))
    print(f"各份 {min(per_set):.4f}–{max(per_set):.4f}（{len(per_set)} 份）")
    p, y, _ = [np.concatenate(v) for v in zip(*agg["期望得分"])]
    cm = pd.crosstab(pd.Series([RANKS[i] for i in y], name="正解"), pd.Series([RANKS[i] for i in p], name="預測"))
    print("\n混淆矩陣（期望得分，列 = 正解）：")
    print(cm.reindex(index=RANKS, columns=RANKS, fill_value=0).to_string())
    if args.save:
        pd.DataFrame(rows).to_csv(args.save, index=False)
    if low_rows:
        lr = pd.DataFrame(low_rows)
        lr["s"] = official(lr["pred_exp"].to_numpy(), lr["true"].to_numpy())
        per_r = lr.groupby("true")["s"].mean()
        print(f"\n低活躍題（{len(lr):,} 題；各等級平均）分數 {per_r.mean():.4f}；直接平均 {lr['s'].mean():.4f}；"
              f"各盤數 " + "  ".join(f"{k}盤 {lr[lr['n'] == k]['s'].mean():.4f}" for k in SIZES if (lr['n'] == k).any()))
        print("  各等級：", {RANKS[k]: round(v, 3) for k, v in per_r.items()})
        if args.save:
            lr.drop(columns="s").to_csv(os.path.splitext(args.save)[0] + "_low.csv", index=False)


if __name__ == "__main__":
    main()
