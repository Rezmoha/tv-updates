#!/usr/bin/env python3
"""
Cinephile Live Movie Predictor Trainer v3 (v7 Zero-Leakage Tier 1 + Portable JS Tier 2).

Produces `letterboxd/reza_mohammadi_scores.json` (~700 KB raw / ~210 KB gzipped) containing:
  - Tier 1 (`s`, `tw`, `c`): Strictly zero-leakage, 5-fold CV OLS-calibrated v7 predictions for ALL
    ~40,000+ movies (numVotes >= 2,500 OR MovieLens count >= 10 OR >= 2 circle raters, spanning IMDb
    1.5..9.5, 1920–2026) using missing-aware 16-dim Golden Circle + fold-aware EASE^R + SVD-64 +
    Clean Tag Genome + inner-OOF 400 Taste-Twins + year-free BGE-384 + Simplex-stacked ensembles.
  - Tier 2 (`live`): Teacher-distilled portable JS scorer runnable in <1ms on Samsung Tizen 4.0
    (Chromium 56) for ANY brand-new / future movie (2027+) using ONLY live page/TMDB metadata:
      * Distilled entity affinities with director-residualized countries & languages
      * Dual teacher-distilled TF-IDF vocabularies (supervised + human-distilled + BGE-distilled)
      * Calibrated Portable JS Ridge + 3-seed Portable JS 2-layer GELU MLP with TMDB-modality dropout
  - Exact 5-tier quality thresholds calibrated on Reza's true rating curve:
      < 2.30★ Weak | 2.30–2.84★ Medium | 2.85–3.39★ Good | 3.40–3.99★ Great | >= 4.00★ Masterpiece

Usage:
  /tmp/ml_work/venv/bin/python -u scripts/train_live_predictor.py \
    --profile letterboxd/reza_mohammadi.json \
    --following letterboxd/reza_mohammadi_following.json \
    --rss /tmp/ml_work/data/letterboxd_rss.xml \
    --data-dir /tmp/ml_work/data \
    --cache-dir /tmp/ml_work/cache \
    --out letterboxd/reza_mohammadi_scores.json
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
from datetime import datetime, timezone
import glob
import json
import math
import re
import sys
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import train_neural_model as tm  # noqa: E402

# Calibrated 5-level quality thresholds (Weak / Medium / Good / Great / Masterpiece)
TIER_EDGES = [2.30, 2.85, 3.40, 4.00]
TIER_NAMES = ["Weak", "Medium", "Good", "Great", "Masterpiece"]

# Exact static columns shared identically between Python and live JS inference:
# [imdb_r, imdb_bayes, log_votes, tmdb_r, tmdb_v, imdb_tmdb_diff, runtime, log_budget, has_budget, is_non_en, intl_acclaim, 22 genres]
# (Excludes col 7 = aka_log since TitleScreen does not have IMDb AKA count)
LIVE_STATIC_COLS = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11] + list(range(12, 12 + len(tm.GENRE_LIST)))

# Compact explicit stopword list shared identically with JS (minimal — IDF already handles frequencies)
STOP_WORDS = sorted({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "has", "have", "had",
    "his", "her", "their", "its", "into", "about", "after", "before", "when", "where", "who", "whom",
    "which", "what", "while", "through", "between", "over", "under", "out", "off", "down", "back",
    "they", "them", "she", "him", "you", "your", "our", "but", "not", "all", "can", "will", "would",
    "could", "should", "one", "two", "more", "most", "some", "such", "only", "also", "than", "then",
    "there", "here", "been", "being", "film", "movie", "story", "life", "man", "woman", "young",
    "new", "find", "finds", "must", "take", "takes", "get", "gets", "make", "makes", "become", "becomes",
})


def norm_entity_key(s: str) -> str:
    """Canonical lowercase ASCII key shared identically between Python & JS entity tables."""
    return tm.norm_title(s)


def parse_norm_entities(df: pd.DataFrame) -> dict[str, list[list[str]]]:
    specs = [
        ("directors", 2),
        ("writers", 3),
        ("cinematographers", 2),
        ("cast", 6),
        ("production_companies", 4),
        ("production_countries", 3),
        ("original_language", 1),
    ]
    out: dict[str, list[list[str]]] = {}
    for col, lim in specs:
        col_list = []
        for raw in df[col].tolist():
            items = [norm_entity_key(x) for x in tm.parse_csv_items(str(raw or ""), lim)]
            col_list.append([x for x in items if x])
        out[col] = col_list
    return out


def build_live_text(df: pd.DataFrame) -> list[str]:
    """Build exact live text string from keywords + tagline + overview (mirrors JS live scorer)."""
    out = []
    for row in df[["keywords", "tagline", "overview"]].itertuples(index=False):
        parts = []
        kw = str(row.keywords or "").strip()
        if kw:
            clean_kw = kw.replace(",", " ")
            parts.append(clean_kw)
            parts.append(clean_kw)
        tg = str(row.tagline or "").strip()
        if tg:
            parts.append(tg)
        ov = str(row.overview or "").strip()
        if ov:
            parts.append(ov[:420])
        out.append(" ".join(parts))
    return out


def to_tier(arr: np.ndarray) -> np.ndarray:
    return np.digitize(arr, TIER_EDGES)


def eval_accuracy(y_true: np.ndarray, y_pred: np.ndarray, years: np.ndarray, name: str) -> dict[str, Any]:
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    r = float(pearsonr(y_true, y_pred)[0])
    rho = float(spearmanr(y_true, y_pred)[0])
    t_true = to_tier(y_true)
    t_pred = to_tier(y_pred)
    exact = float(np.mean(t_true == t_pred))
    within1 = float(np.mean(np.abs(t_true - t_pred) <= 1))
    extreme = float(np.mean(np.abs(t_true - t_pred) >= 3))
    slope, intercept = np.polyfit(y_pred, y_true, 1)

    n10 = max(1, len(y_true) // 10)
    top_idx = np.argsort(-y_pred)[:n10]
    hit35 = float(np.mean(y_true[top_idx] >= 3.5))
    hit40 = float(np.mean(y_true[top_idx] >= 4.0))

    drhos = []
    dec_map = {}
    for dname, lo, hi in [
        ("classic", 1900, 1979),
        ("80s-90s", 1980, 1999),
        ("2000s", 2000, 2009),
        ("2010s", 2010, 2019),
        ("2020s", 2020, 2026),
    ]:
        m = (years >= lo) & (years <= hi)
        if m.sum() >= 20:
            v = float(spearmanr(y_true[m], y_pred[m])[0])
            drhos.append(v)
            dec_map[dname] = round(v, 3)

    within_dec = float(np.mean(drhos)) if drhos else 0.0
    print(
        f"  [{name:32s}] RMSE={rmse:.3f} MAE={mae:.3f} r={r:.3f} rho={rho:.3f} | "
        f"WithinDec={within_dec:.3f}(10s:{dec_map.get('2010s',0):.3f} 20s:{dec_map.get('2020s',0):.3f}) | "
        f"Top10%>=3.5={hit35*100:4.1f}% | Tier<=1={within1*100:5.1f}% err>=3={extreme*100:3.1f}% | cal={slope:.2f}x{intercept:+.2f}",
        flush=True,
    )
    return {
        "rmse": round(rmse, 3),
        "mae": round(mae, 3),
        "pearson": round(r, 3),
        "spearman": round(rho, 3),
        "withinDecadeSpearman": round(within_dec, 3),
        "topDecileHitRate": round(hit35, 3),
        "topDecileMasterpieceRate": round(hit40, 3),
        "tierExactRate": round(exact, 3),
        "tierWithin1Rate": round(within1, 3),
        "extremeErrorRate": round(extreme, 3),
        "calSlope": round(float(slope), 3),
        "calIntercept": round(float(intercept), 3),
    }


def print_calibration(y_true: np.ndarray, y_pred: np.ndarray, label: str):
    tp = to_tier(y_pred)
    print(f"\n  Calibration Breakdown — {label}:", flush=True)
    for k, tname in enumerate(TIER_NAMES):
        m = tp == k
        if m.sum() == 0:
            print(f"    {tname:11s}: n=  0", flush=True)
        else:
            print(
                f"    {tname:11s}: n={m.sum():3d} | pred={y_pred[m].mean():.2f}★ | true={y_true[m].mean():.2f}★ | "
                f"true>=3.5={np.mean(y_true[m]>=3.5)*100:5.1f}% | true<=2.5={np.mean(y_true[m]<=2.5)*100:5.1f}%",
                flush=True,
            )


class PortableLiveMLP(nn.Module):
    """Compact 2-layer GELU residual MLP (~5 KB JSON) runnable in <0.5ms on Chromium 56."""

    def __init__(self, d_in: int):
        super().__init__()
        self.fc1 = nn.Linear(d_in, 24)
        self.fc2 = nn.Linear(24, 12)
        self.out = nn.Linear(12, 1)
        self.skip = nn.Linear(d_in, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc1(x))
        h = F.dropout(h, p=0.25, training=self.training)
        h = F.gelu(self.fc2(h))
        h = F.dropout(h, p=0.15, training=self.training)
        return self.out(h).squeeze(-1) + 0.5 * self.skip(x).squeeze(-1)


def apply_tmdb_modality_dropout(X: np.ndarray, rng: np.random.Generator, prob: float = 0.20) -> np.ndarray:
    """
    Randomly mask TMDB-only features on `prob` fraction of rows during training so the
    portable JS MLP generalizes smoothly even when TMDB is unavailable or a film is brand-new!
    Column layout of X_live (44 cols):
      0..7: entities [dir_mean, dir_max, wri, dop, cast, studio, country, lang]
      8..18: scalars [imdb_r, imdb_bayes, log_votes, tmdb_r, tmdb_v, diff, runtime, log_budget, has_budget, is_non_en, intl_acclaim]
      19..40: 22 genres
      41..43: [tx_sup, tx_cf_dist, tx_bge_dist]
    """
    X_out = X.copy()
    mask = rng.random(len(X)) < prob
    if mask.any():
        # Zero standardized TMDB-only columns (dop=3, studio=5, tmdb_r=11, tmdb_v=12, diff=13, log_budget=15, has_budget=16)
        X_out[mask, 3] = 0.0
        X_out[mask, 5] = 0.0
        X_out[mask, 11] = X_out[mask, 8]
        X_out[mask, 12] = X_out[mask, 10]
        X_out[mask, 13] = 0.0
        X_out[mask, 15] = 0.0
        X_out[mask, 16] = 0.0
    return X_out


def train_portable_mlp_models(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    n_seeds: int = 3,
    epochs: int = 45,
) -> tuple[list[PortableLiveMLP], float, float]:
    y_mu = float(np.average(y_tr, weights=w_tr))
    y_sd = float(max(y_tr.std(), 0.5))
    yt = torch.tensor((y_tr - y_mu) / y_sd, dtype=torch.float32)
    wt = torch.tensor(w_tr, dtype=torch.float32)
    N = len(X_tr)
    bs = 256 if N > 2500 else 64
    torch.set_num_threads(1)

    models: list[PortableLiveMLP] = []
    for seed in range(n_seeds):
        torch.manual_seed(2027 + seed * 53)
        rng = np.random.default_rng(2027 + seed * 53)
        net = PortableLiveMLP(X_tr.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=3.0e-3, weight_decay=3.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        net.train()
        for _ in range(epochs):
            X_ep = torch.tensor(apply_tmdb_modality_dropout(X_tr, rng, prob=0.18), dtype=torch.float32)
            perm = rng.permutation(N)
            for i0 in range(0, N, bs):
                idx = perm[i0:i0 + bs]
                if len(idx) < 8:
                    continue
                opt.zero_grad()
                p = net(X_ep[idx])
                loss = (F.huber_loss(p, yt[idx], delta=1.0, reduction="none") * wt[idx]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
                opt.step()
            sched.step()
        net.eval()
        models.append(net)
    return models, y_mu, y_sd


def predict_portable_mlp(models: list[PortableLiveMLP], y_mu: float, y_sd: float, X: np.ndarray) -> np.ndarray:
    xt = torch.tensor(X, dtype=torch.float32)
    preds = []
    with torch.no_grad():
        for net in models:
            out_chunks = []
            for i0 in range(0, len(xt), 4096):
                out_chunks.append(net(xt[i0:i0 + 4096]).numpy())
            preds.append(np.concatenate(out_chunks) * y_sd + y_mu)
    return np.mean(preds, axis=0).astype(np.float32)


def export_mlp_weights(models: list[PortableLiveMLP], y_mu: float, y_sd: float) -> dict[str, Any]:
    def rmat(t: torch.Tensor) -> list[list[float]]:
        return [[round(float(v), 4) for v in row] for row in t.detach().cpu().numpy()]

    def rvec(t: torch.Tensor) -> list[float]:
        return [round(float(v), 4) for v in t.detach().cpu().numpy()]

    nets = []
    for net in models:
        nets.append({
            "w1": rmat(net.fc1.weight),
            "b1": rvec(net.fc1.bias),
            "w2": rmat(net.fc2.weight),
            "b2": rvec(net.fc2.bias),
            "wo": rvec(net.out.weight.squeeze(0)),
            "bo": round(float(net.out.bias.item()), 4),
            "ws": rvec(net.skip.weight.squeeze(0)),
            "bs": round(float(net.skip.bias.item()), 4),
        })
    return {"yMu": round(y_mu, 4), "ySd": round(y_sd, 4), "nets": nets}


def load_merged_bge_map(cache_dir: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Merge cached v7 year-free BGE embeddings (falling back to older bge_emb_*.npz only if v7 is absent)."""
    v7_files = sorted(glob.glob(os.path.join(cache_dir, "bge_emb_v7_*.npz")), key=os.path.getmtime, reverse=True)
    files = v7_files if v7_files else sorted(glob.glob(os.path.join(cache_dir, "bge_emb_*.npz")), key=os.path.getmtime, reverse=True)
    bge_map: dict[str, np.ndarray] = {}
    proto: dict[str, np.ndarray] = {}
    for p in files:
        d = np.load(p, allow_pickle=True)
        tcs = d["tconsts"].tolist()
        emb = d["emb"]
        for i, tc in enumerate(tcs):
            if tc not in bge_map:
                bge_map[tc] = emb[i].astype(np.float32)
        if not proto:
            for k in ("arthouse", "thriller", "light_warm", "bleak_dark"):
                if f"proto_{k}" in d:
                    proto[k] = d[f"proto_{k}"].astype(np.float32)
    return bge_map, proto


def fit_distilled_entities(
    tr_p: dict[str, list[list[str]]],
    tr_resid: np.ndarray,
    un_p: dict[str, list[list[str]]],
    un_resid: np.ndarray,
    un_idx: np.ndarray,
) -> tuple[dict[str, dict[str, tuple[float, float]]], np.ndarray]:
    """
    Fit teacher-distilled entity tables.
    v3 fix: Countries & languages are fitted on DIRECTOR-RESIDUALIZED targets with heavy shrinkage
    (prior_m=28/30, max_abs=0.22/0.20) so loving an auteur never inflates random local dramas.
    Returns (tables, tr_resid_nodir).
    """
    craft_specs = [
        ("directors", 2.4, 0.35, 1.25),
        ("writers", 2.8, 0.30, 1.00),
        ("cinematographers", 2.5, 0.30, 0.85),
        ("cast", 3.8, 0.25, 0.80),
        ("production_companies", 5.5, 0.28, 0.55),
    ]
    tables: dict[str, dict[str, tuple[float, float]]] = {}
    for col, prior_m, tw, max_abs in craft_specs:
        sums: dict[str, float] = collections.defaultdict(float)
        wcnt: dict[str, float] = collections.defaultdict(float)
        for ents, r in zip(tr_p[col], tr_resid):
            rv = float(r)
            for e in ents:
                sums[e] += rv
                wcnt[e] += 1.0
        col_un = un_p[col]
        for idx_u, r in zip(un_idx, un_resid):
            rv = float(r)
            for e in col_un[idx_u]:
                sums[e] += tw * rv
                wcnt[e] += tw
        tables[col] = {
            e: (float(np.clip(sums[e] / (wc + prior_m), -max_abs, max_abs)), wc)
            for e, wc in wcnt.items()
        }

    # Residualize out director affinity before fitting country & language!
    dir_tbl = tables["directors"]
    tr_dir_loo = np.zeros(len(tr_resid), dtype=np.float32)
    for i, ents in enumerate(tr_p["directors"]):
        hits = []
        for e in ents:
            info = dir_tbl.get(e)
            if info is None or info[1] <= 1.05:
                continue
            w, wc = info
            s = w * (wc + 2.4) - float(tr_resid[i])
            hits.append(s / ((wc - 1.0) + 2.4))
        if hits:
            tr_dir_loo[i] = float(np.mean(hits))
    tr_resid_nd = (tr_resid - 0.70 * tr_dir_loo).astype(np.float32)

    un_dir_sc = np.zeros(len(un_idx), dtype=np.float32)
    col_un_d = un_p["directors"]
    for pos_u, idx_u in enumerate(un_idx):
        hits = [dir_tbl[e][0] for e in col_un_d[idx_u] if e in dir_tbl]
        if hits:
            un_dir_sc[pos_u] = float(np.mean(hits))
    un_resid_nd = (un_resid - 0.70 * un_dir_sc).astype(np.float32)

    geo_specs = [
        ("production_countries", 28.0, 0.20, 0.22),
        ("original_language", 30.0, 0.20, 0.20),
    ]
    for col, prior_m, tw, max_abs in geo_specs:
        sums = collections.defaultdict(float)
        wcnt = collections.defaultdict(float)
        for ents, r in zip(tr_p[col], tr_resid_nd):
            rv = float(r)
            for e in ents:
                sums[e] += rv
                wcnt[e] += 1.0
        col_un = un_p[col]
        for idx_u, r in zip(un_idx, un_resid_nd):
            rv = float(r)
            for e in col_un[idx_u]:
                sums[e] += tw * rv
                wcnt[e] += tw
        tables[col] = {
            e: (float(np.clip(sums[e] / (wc + prior_m), -max_abs, max_abs)), wc)
            for e, wc in wcnt.items()
        }
    return tables, tr_resid_nd


def score_distilled_entities(
    pdict: dict[str, list[list[str]]],
    tables: dict[str, dict[str, tuple[float, float]]],
    is_self: bool = False,
    tr_resid: np.ndarray | None = None,
    tr_resid_nd: np.ndarray | None = None,
) -> np.ndarray:
    specs = [
        ("directors", 2.4, True, False),
        ("writers", 2.8, False, False),
        ("cinematographers", 2.5, False, False),
        ("cast", 3.8, False, False),
        ("production_companies", 5.5, False, False),
        ("production_countries", 28.0, False, True),
        ("original_language", 30.0, False, True),
    ]
    cols_out = []
    for col, prior_m, want_max, use_nd in specs:
        aff = tables[col]
        plist = pdict[col]
        n = len(plist)
        m_arr = np.zeros(n, dtype=np.float32)
        x_arr = np.zeros(n, dtype=np.float32) if want_max else None
        r_vec = (tr_resid_nd if (use_nd and tr_resid_nd is not None) else tr_resid) if is_self else None
        for i, ents in enumerate(plist):
            if not ents:
                continue
            hits = []
            for e in ents:
                info = aff.get(e)
                if info is None:
                    continue
                w, wc = info
                if is_self and r_vec is not None:
                    if wc <= 1.05:
                        continue
                    s = w * (wc + prior_m) - float(r_vec[i])
                    w = s / ((wc - 1.0) + prior_m)
                hits.append(w)
            if hits:
                m_arr[i] = float(np.mean(hits))
                if x_arr is not None:
                    x_arr[i] = float(hits[int(np.argmax(np.abs(hits)))])
        cols_out.append(m_arr)
        if x_arr is not None:
            cols_out.append(x_arr)
    return np.column_stack(cols_out).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description="Train Tier 1 Lookup + Tier 2 Portable JS Live Movie Scorer (v3 / v7 Circle)")
    ap.add_argument("--profile", default="letterboxd/reza_mohammadi.json")
    ap.add_argument("--following", default="")
    ap.add_argument("--rss", default="")
    ap.add_argument("--data-dir", default="/tmp/ml_work/data")
    ap.add_argument("--cache-dir", default="/tmp/ml_work/cache")
    ap.add_argument("--out", default="letterboxd/reza_mohammadi_scores.json")
    args = ap.parse_args()

    t0 = time.time()
    profile = tm.load_user_profile(args.profile, args.rss or None)
    following_data = tm.load_following_data(args.following or None)
    df, aka_map = tm.build_or_load_universe(args.data_dir, args.cache_dir, profile, following_data)
    matched_ratings, *_ = tm.match_profile_to_universe(df, aka_map, profile)
    cf = tm.compute_or_load_cf(args.data_dir, args.cache_dir, df, matched_ratings)
    circle = tm.match_following_to_universe(df, aka_map, following_data)
    has_circle = circle is not None

    mids_col = df["ml32Id"].tolist()
    for col, sk, vk, dft in [
        ("ease_z", "ease_mids", "ease_z_scores", 0.0),
        ("ease_l", "ease_mids", "ease_l_scores", 0.0),
        ("ml_count", "ml_all_mids", "ml_count", 0),
        ("ml_mean", "ml_all_mids", "ml_mean", 0.0),
        ("twin_z", "ml_all_mids", "twin_z_shrunk", 0.0),
        ("twin_love_raw", "ml_all_mids", "twin_love_raw", 0.0),
        ("twin_love_shrunk", "ml_all_mids", "twin_love_shrunk", 0.40),
        ("twin_count", "ml_all_mids", "twin_count", 0),
    ]:
        mp = dict(zip(cf[sk].tolist(), cf[vk].tolist()))
        df[col] = np.array([mp.get(m, dft) for m in mids_col], dtype=np.float32 if isinstance(dft, float) else np.int32)

    if circle is not None:
        tc_to_cid = circle["tc_to_cid"]
        rcnt = circle["raw_count"]
        df["circle_count"] = np.array(
            [int(rcnt[tc_to_cid[tc]]) if tc in tc_to_cid else 0 for tc in df["tconst"].tolist()],
            dtype=np.int32,
        )
    else:
        df["circle_count"] = np.zeros(len(df), dtype=np.int32)

    tr_mask = df["tconst"].isin(matched_ratings)
    tr_df = df[tr_mask].copy().reset_index(drop=True)

    # Full Tier 1 Scoring Universe: ALL movies with >= 2,500 IMDb votes OR >= 10 ML32M ratings
    # OR rated by >= 2 accounts in the user's Letterboxd following circle (captures 2024–2026 festival & Iranian films!)
    score_mask = (df["titleType"] == "movie") & (
        (df["numVotes"] >= 2500) | (df["ml_count"] >= 10) | (df["circle_count"] >= 2)
    )
    all_df = df[score_mask & (~tr_mask)].copy().reset_index(drop=True)

    bge_map, proto_embs = load_merged_bge_map(args.cache_dir)
    missing_tr_bge = [tc for tc in tr_df["tconst"] if tc not in bge_map]
    if missing_tr_bge:
        raise RuntimeError(
            f"Missing v7 BGE embeddings for {len(missing_tr_bge)} training films in {args.cache_dir}. "
            f"Run train_neural_model.py first!"
        )
    tr_bge = np.stack([bge_map[tc] for tc in tr_df["tconst"]]).astype(np.float32)
    all_has_bge = np.array([tc in bge_map for tc in all_df["tconst"]], dtype=bool)
    all_bge = np.zeros((len(all_df), tr_bge.shape[1]), dtype=np.float32)
    for i, tc in enumerate(all_df["tconst"].tolist()):
        v = bge_map.get(tc)
        if v is not None:
            all_bge[i] = v

    svd_idx_map = {int(m): i for i, m in enumerate(cf["svd_mids"].tolist())}
    svd_all = cf["svd_item_emb"]

    def extract_svd(dframe: pd.DataFrame) -> np.ndarray:
        out = np.zeros((len(dframe), svd_all.shape[1]), dtype=np.float32)
        for i, m32 in enumerate(dframe["ml32Id"].tolist()):
            idx = svd_idx_map.get(int(m32))
            if idx is not None:
                out[i] = svd_all[idx]
        return out

    tr_svd = extract_svd(tr_df)
    all_svd = extract_svd(all_df)

    gen_mid_map, gen_mat_all, clean_tags = tm.load_clean_genome(args.data_dir, args.cache_dir, df)

    def extract_gen(dframe: pd.DataFrame) -> np.ndarray:
        out = np.zeros((len(dframe), len(clean_tags)), dtype=np.float32)
        for i, m25 in enumerate(dframe["ml25Id"].tolist()):
            idx = gen_mid_map.get(int(m25))
            if idx is not None:
                out[i] = gen_mat_all[idx]
        return out

    tr_gen = extract_gen(tr_df)
    all_gen = extract_gen(all_df)

    tr_parsed = parse_norm_entities(tr_df)
    all_parsed = parse_norm_entities(all_df)
    tr_static = tm.precompute_static_scalars(tr_df)
    all_static = tm.precompute_static_scalars(all_df)
    tr_texts = build_live_text(tr_df)
    all_texts = build_live_text(all_df)

    y_raw = np.array([matched_ratings[tc]["rating"] for tc in tr_df["tconst"]], dtype=np.float32)
    y_liked = np.array([1.0 if matched_ratings[tc]["liked"] else 0.0 for tc in tr_df["tconst"]], dtype=np.float32)
    tr_years = tr_df["year"].to_numpy(dtype=np.int32)
    tr_decades = np.array([tm.decade_bucket(int(y)) for y in tr_years])
    # Era-balanced Hit label (identical to train_neural_model.py v7!)
    y_era_hit = (
        ((tr_years < 2000) & (y_raw >= 4.0))
        | ((tr_years >= 2000) & (y_raw >= 3.5))
        | (y_liked > 0.5)
    ).astype(np.float32)
    tr_ml_ids = tr_df["ml32Id"].to_numpy(dtype=np.int32)
    all_ml_ids = all_df["ml32Id"].to_numpy(dtype=np.int32)
    tr_tconsts = tr_df["tconst"].tolist()
    all_tconsts = all_df["tconst"].tolist()
    global_mean = float(y_raw.mean())

    # Unlabeled distillation subsets: high-confidence MovieLens CF OR >= 3 Letterboxd Circle raters (incl. 2024–2026!)
    cf_dist_idx = np.where(
        (all_df["ml_count"].to_numpy(dtype=np.int32) >= 15)
        | (all_df["circle_count"].to_numpy(dtype=np.int32) >= 3)
    )[0]
    bge_dist_idx = np.where(all_has_bge)[0]

    print(
        f"[init] train={len(tr_df)} | tier1_movies={len(all_df):,} "
        f"(has_BGE={all_has_bge.sum():,}, has_ML={(all_df['ml_count']>0).sum():,}, "
        f"has_Circle={(all_df['circle_count']>=2).sum():,}, imdb<6.5={(all_df['imdbRating']<6.5).sum():,}) "
        f"| distill_human={len(cf_dist_idx):,} distill_bge={len(bge_dist_idx):,} in {time.time()-t0:.1f}s",
        flush=True,
    )

    # ==========================================================================
    # Strict 5-Fold Zero-Leakage CV for Tier 1 (Simplex-Stacked) & Tier 2 Live JS
    # ==========================================================================
    strata = [
        f"{'hi' if r >= 4.0 else ('mid' if r >= 3.0 else 'lo')}_{'mod' if y >= 2010 else 'old'}"
        for r, y in zip(y_raw, tr_years)
    ]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    N_tr, N_all = len(tr_df), len(all_df)

    # Per-expert OOF & Catalog arrays so exact Simplex Stacking + Per-Regime OLS can be fitted post-CV!
    oof_nc_bge_m = np.zeros((N_tr, 4), dtype=np.float32)    # ET, SVR, LGB, CF_Ridge
    oof_nc_csb_m = np.zeros((N_tr, 3), dtype=np.float32)    # ET, SVR, Meta_Ridge
    oof_nc_cf_m = np.zeros((N_tr, 3), dtype=np.float32)     # ET, SVR, CF_Ridge
    oof_fcb_m = np.zeros((N_tr, 4), dtype=np.float32)       # ET, SVR, LGB, CircleCF_Ridge
    oof_cnb_m = np.zeros((N_tr, 4), dtype=np.float32)       # ET, SVR, LGB, CircleMeta_Ridge
    oof_fcnb_m = np.zeros((N_tr, 3), dtype=np.float32)      # ET, SVR, CircleCF_Ridge
    oof_cnnb_m = np.zeros((N_tr, 3), dtype=np.float32)      # ET, SVR, CircleMeta_Ridge

    all_nc_bge_m = np.zeros((N_all, 4), dtype=np.float32)
    all_nc_csb_m = np.zeros((N_all, 3), dtype=np.float32)
    all_nc_cf_m = np.zeros((N_all, 3), dtype=np.float32)
    all_fcb_m = np.zeros((N_all, 4), dtype=np.float32)
    all_cnb_m = np.zeros((N_all, 4), dtype=np.float32)
    all_fcnb_m = np.zeros((N_all, 3), dtype=np.float32)
    all_cnnb_m = np.zeros((N_all, 3), dtype=np.float32)

    oof_t1_mp = np.zeros(N_tr, dtype=np.float32)
    oof_c_cov = np.zeros(N_tr, dtype=np.float32)
    oof_t2_ridge = np.zeros(N_tr, dtype=np.float32)
    oof_t2_mlp = np.zeros(N_tr, dtype=np.float32)
    oof_t2_blend = np.zeros(N_tr, dtype=np.float32)
    oof_t2_degraded = np.zeros(N_tr, dtype=np.float32)
    all_pred_mp_nc = np.zeros(N_all, dtype=np.float32)
    all_pred_mp_fc = np.zeros(N_all, dtype=np.float32)

    # Fit shared TF-IDF vocabulary once over universe (unsupervised DF counts only — zero label leakage!)
    vec = TfidfVectorizer(
        token_pattern=r"[a-z]{2,}",
        lowercase=True,
        stop_words=STOP_WORDS,
        ngram_range=(1, 2),
        max_features=1600,
        min_df=6,
        sublinear_tf=True,
        norm="l2",
        smooth_idf=True,
    )
    vec.fit(tr_texts + all_texts)
    Xtx_tr_all = vec.transform(tr_texts)
    Xtx_all = vec.transform(all_texts)

    cd = tm.CIRCLE_FEAT_DIM
    print("\n[cv] Running v3 strictly zero-leakage 5-fold CV (fold EASE^R + inner-OOF twins + 16-dim v7 Circle + Tier 2 Distillation)...", flush=True)
    t_cv = time.time()

    for fold, (tr_i, va_i) in enumerate(skf.split(tr_df, strata)):
        tf = time.time()
        fy = y_raw[tr_i]
        flk = y_liked[tr_i]
        feh = y_era_hit[tr_i]
        f_gmean = float(fy.mean())
        f_decs = tr_decades[tr_i]
        f_dmean = {
            d: (float(fy[f_decs == d].mean()) if (f_decs == d).sum() >= 5 else f_gmean)
            for d in ("classic", "1980s", "1990s", "2000s", "2010s", "2020s")
        }
        f_resid = (fy - np.array([f_dmean[d] for d in f_decs], dtype=np.float32)).astype(np.float32)

        # Strictly zero-leakage fold-aware EASE^R + symmetric inner-OOF MovieLens twins
        ez_tr, el_tr = tm.compute_fold_ease_features(cf, tr_ml_ids[tr_i], fy, tr_ml_ids[tr_i], flk)
        ez_va, el_va = tm.compute_fold_ease_features(cf, tr_ml_ids[tr_i], fy, tr_ml_ids[va_i], flk)
        ez_al, el_al = tm.compute_fold_ease_features(cf, tr_ml_ids[tr_i], fy, all_ml_ids, flk)

        tz_tr, tl_tr, tc_tr = tm.compute_fold_twin_features(cf, tr_ml_ids[tr_i], fy, tr_ml_ids[tr_i], is_train_self=True, fold_seed=150 + fold)
        tz_va, tl_va, tc_va = tm.compute_fold_twin_features(cf, tr_ml_ids[tr_i], fy, tr_ml_ids[va_i], is_train_self=False)
        tz_al, tl_al, tc_al = tm.compute_fold_twin_features(cf, tr_ml_ids[tr_i], fy, all_ml_ids, is_train_self=False)

        tr_p = {k: [v[i] for i in tr_i] for k, v in tr_parsed.items()}
        va_p = {k: [v[i] for i in va_i] for k, v in tr_parsed.items()}

        inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=100 + fold)
        ibins = (fy >= 3.5).astype(int)

        def fit_oof3(Xm_tr, Xm_va, Xm_al, alphas, m_tr=None, m_va=None, m_al=None):
            if m_tr is None:
                m_tr = np.ones(len(tr_i), dtype=bool)
            if m_va is None:
                m_va = np.ones(len(va_i), dtype=bool)
            if m_al is None:
                m_al = np.ones(N_all, dtype=bool)
            fm = RidgeCV(alphas=alphas).fit(Xm_tr[m_tr], fy[m_tr])
            vp = np.where(m_va, fm.predict(Xm_va), f_gmean).astype(np.float32)
            ap_out = np.full(N_all, f_gmean, dtype=np.float32)
            if m_al.any():
                ap_out[m_al] = fm.predict(Xm_al[m_al]).astype(np.float32)
            tp = np.full(len(tr_i), f_gmean, dtype=np.float32)
            for itr, iva in inner_skf.split(tr_i, ibins):
                mt, mv = m_tr[itr], m_tr[iva]
                if mt.sum() >= 20 and mv.sum() > 0:
                    mi = RidgeCV(alphas=alphas).fit(Xm_tr[itr][mt], fy[itr][mt])
                    tp[iva[mv]] = mi.predict(Xm_tr[iva][mv]).astype(np.float32)
            return tp, vp, ap_out, fm

        has_g_tr = np.linalg.norm(tr_gen[tr_i], axis=1) > 0.01
        has_g_va = np.linalg.norm(tr_gen[va_i], axis=1) > 0.01
        has_g_al = np.linalg.norm(all_gen, axis=1) > 0.01
        has_s_tr = np.linalg.norm(tr_svd[tr_i], axis=1) > 0.01
        has_s_va = np.linalg.norm(tr_svd[va_i], axis=1) > 0.01
        has_s_al = np.linalg.norm(all_svd, axis=1) > 0.01

        b_tr, b_va, b_al, _ = fit_oof3(tr_bge[tr_i], tr_bge[va_i], all_bge, np.logspace(-0.5, 2.5, 12), None, None, all_has_bge)
        g_tr, g_va, g_al, _ = fit_oof3(tr_gen[tr_i], tr_gen[va_i], all_gen, np.logspace(0.5, 3.5, 12), has_g_tr, has_g_va, has_g_al)
        s_tr, s_va, s_al, _ = fit_oof3(tr_svd[tr_i], tr_svd[va_i], all_svd, np.logspace(0.0, 3.0, 12), has_s_tr, has_s_va, has_s_al)
        tx_tr_sup, tx_va_sup, tx_al_sup, _ = fit_oof3(Xtx_tr_all[tr_i], Xtx_tr_all[va_i], Xtx_all, np.logspace(-0.5, 2.5, 12))

        dir_a = tm.fit_entity_aff_parsed(tr_p["directors"], f_resid, 2.2, max_abs=1.2)
        wri_a = tm.fit_entity_aff_parsed(tr_p["writers"], f_resid, 2.8, max_abs=1.0)
        dop_a = tm.fit_entity_aff_parsed(tr_p["cinematographers"], f_resid, 2.5, max_abs=0.8)
        cas_a = tm.fit_entity_aff_parsed(tr_p["cast"], f_resid, 3.5, max_abs=0.8)
        cmp_a = tm.fit_entity_aff_parsed(tr_p["production_companies"], f_resid, 5.5, max_abs=0.55)
        # Director-residualized country & language affinities!
        tr_dir_loo_f, _ = tm.score_entity_parsed(tr_p["directors"], dir_a, is_same_train=True, tr_residuals=f_resid, prior_m=2.2)
        f_resid_nd = (f_resid - 0.70 * tr_dir_loo_f).astype(np.float32)
        ctr_a = tm.fit_entity_aff_parsed(tr_p["production_countries"], f_resid_nd, 28.0, max_abs=0.22)
        lng_a = tm.fit_entity_aff_parsed(tr_p["original_language"], f_resid_nd, 30.0, max_abs=0.20)

        def score_fold_ent(pdict, is_self=False):
            rl = f_resid if is_self else None
            rl_nd = f_resid_nd if is_self else None
            dm, dx = tm.score_entity_parsed(pdict["directors"], dir_a, is_self, rl, 2.2)
            wm, _ = tm.score_entity_parsed(pdict["writers"], wri_a, is_self, rl, 2.8)
            om, _ = tm.score_entity_parsed(pdict["cinematographers"], dop_a, is_self, rl, 2.5)
            cm, _ = tm.score_entity_parsed(pdict["cast"], cas_a, is_self, rl, 3.5)
            sm, _ = tm.score_entity_parsed(pdict["production_companies"], cmp_a, is_self, rl, 5.5)
            tm_, _ = tm.score_entity_parsed(pdict["production_countries"], ctr_a, is_self, rl_nd, 28.0)
            lm, _ = tm.score_entity_parsed(pdict["original_language"], lng_a, is_self, rl_nd, 30.0)
            return np.column_stack([dm, dx, wm, om, cm, sm, tm_, lm]).astype(np.float32)

        E_tr = score_fold_ent(tr_p, True)
        E_va = score_fold_ent(va_p, False)
        E_al = score_fold_ent(all_parsed, False)

        hi_m, lo_m = f_resid >= 0.45, f_resid <= -0.55
        if hi_m.sum() < 5:
            hi_m = fy >= 4.0
        if lo_m.sum() < 5:
            lo_m = fy <= 2.0
        c_hi = tr_bge[tr_i][hi_m].mean(axis=0); c_hi /= max(float(np.linalg.norm(c_hi)), 1e-6)
        c_lo = tr_bge[tr_i][lo_m].mean(axis=0); c_lo /= max(float(np.linalg.norm(c_lo)), 1e-6)

        def bge_feats(B, b_oof):
            sh = B @ c_hi
            sl = B @ c_lo
            return np.column_stack([sh, sl, sh - sl, b_oof]).astype(np.float32)

        BF_tr = bge_feats(tr_bge[tr_i], b_tr)
        BF_va = bge_feats(tr_bge[va_i], b_va)
        BF_al = bge_feats(all_bge, b_al)

        def cf_feats(dframe, ez, el, tz, tl, tc, sp, gp):
            mc = dframe["ml_count"].to_numpy(dtype=np.float32)
            mm = dframe["ml_mean"].to_numpy(dtype=np.float32)
            hm = (mc > 0).astype(np.float32)
            ir = dframe["imdbRating"].to_numpy(dtype=np.float32)
            mmf = np.where(hm > 0, mm, ir / 2.0).astype(np.float32)
            return np.column_stack([ez, el, tz, tl, np.log1p(tc), mmf, np.log1p(mc), hm, sp, gp]).astype(np.float32)

        CF_tr = cf_feats(tr_df.iloc[tr_i], ez_tr, el_tr, tz_tr, tl_tr, tc_tr, s_tr, g_tr)
        CF_va = cf_feats(tr_df.iloc[va_i], ez_va, el_va, tz_va, tl_va, tc_va, s_va, g_va)
        CF_al = cf_feats(all_df, ez_al, el_al, tz_al, tl_al, tc_al, s_al, g_al)

        al_ml_cov = np.clip(all_df["ml_count"].to_numpy(dtype=np.float32) / 40.0, 0.0, 1.0)

        # --- NO-CIRCLE TEACHERS (used when circle_count == 0!) ---
        X_nc_tr = np.hstack([CF_tr, E_tr, tr_static[tr_i], BF_tr, tx_tr_sup[:, None]])
        X_nc_va = np.hstack([CF_va, E_va, tr_static[va_i], BF_va, tx_va_sup[:, None]])
        X_nc_al = np.hstack([CF_al, E_al, all_static, BF_al, tx_al_sup[:, None]])

        et_nc = ExtraTreesRegressor(n_estimators=350, max_depth=9, min_samples_leaf=8, max_features=0.45, random_state=42 + fold, n_jobs=-1).fit(X_nc_tr, fy)
        sc_nc = StandardScaler().fit(X_nc_tr)
        svr_nc = SVR(kernel="rbf", C=1.5, epsilon=0.12, gamma="scale").fit(sc_nc.transform(X_nc_tr), fy)
        lgb_nc = lgb.LGBMRegressor(
            n_estimators=200, learning_rate=0.025, num_leaves=8, max_depth=3,
            min_child_samples=22, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
            reg_alpha=1.5, reg_lambda=15.0, random_state=42 + fold, n_jobs=-1, verbose=-1
        ).fit(X_nc_tr, fy)
        lin_nc = RidgeCV(alphas=np.logspace(0.5, 3.5, 18)).fit(sc_nc.transform(X_nc_tr), fy)

        oof_nc_bge_m[va_i, 0] = et_nc.predict(X_nc_va).astype(np.float32)
        oof_nc_bge_m[va_i, 1] = svr_nc.predict(sc_nc.transform(X_nc_va)).astype(np.float32)
        oof_nc_bge_m[va_i, 2] = lgb_nc.predict(X_nc_va).astype(np.float32)
        oof_nc_bge_m[va_i, 3] = lin_nc.predict(sc_nc.transform(X_nc_va)).astype(np.float32)

        X_csb_tr = np.hstack([E_tr, tr_static[tr_i], BF_tr, tx_tr_sup[:, None]])
        X_csb_va = np.hstack([E_va, tr_static[va_i], BF_va, tx_va_sup[:, None]])
        X_csb_al = np.hstack([E_al, all_static, BF_al, tx_al_sup[:, None]])
        et_csb = ExtraTreesRegressor(n_estimators=300, max_depth=9, min_samples_leaf=8, max_features=0.45, random_state=142 + fold, n_jobs=-1).fit(X_csb_tr, fy)
        sc_csb = StandardScaler().fit(X_csb_tr)
        svr_csb = SVR(kernel="rbf", C=1.5, epsilon=0.12, gamma="scale").fit(sc_csb.transform(X_csb_tr), fy)
        lin_csb = RidgeCV(alphas=np.logspace(0.5, 3.5, 18)).fit(sc_csb.transform(X_csb_tr), fy)

        oof_nc_csb_m[va_i, 0] = et_csb.predict(X_csb_va).astype(np.float32)
        oof_nc_csb_m[va_i, 1] = svr_csb.predict(sc_csb.transform(X_csb_va)).astype(np.float32)
        oof_nc_csb_m[va_i, 2] = lin_csb.predict(sc_csb.transform(X_csb_va)).astype(np.float32)

        mp_nc_clf = lgb.LGBMClassifier(
            n_estimators=180, learning_rate=0.025, num_leaves=8, max_depth=3,
            min_child_samples=24, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
            reg_alpha=1.5, reg_lambda=15.0, class_weight="balanced", random_state=242 + fold, n_jobs=-1, verbose=-1
        ).fit(X_nc_tr, feh.astype(int))
        va_mp_nc = mp_nc_clf.predict_proba(X_nc_va)[:, 1].astype(np.float32)

        X_nccf_tr = np.hstack([CF_tr, E_tr, tr_static[tr_i], tx_tr_sup[:, None]])
        X_nccf_va = np.hstack([CF_va, E_va, tr_static[va_i], tx_va_sup[:, None]])
        X_nccf_al = np.hstack([CF_al, E_al, all_static, tx_al_sup[:, None]])
        et_nccf = ExtraTreesRegressor(n_estimators=350, max_depth=9, min_samples_leaf=8, max_features=0.45, random_state=342 + fold, n_jobs=-1).fit(X_nccf_tr, fy)
        sc_nccf = StandardScaler().fit(X_nccf_tr)
        svr_nccf = SVR(kernel="rbf", C=1.5, epsilon=0.12, gamma="scale").fit(sc_nccf.transform(X_nccf_tr), fy)
        lin_nccf = RidgeCV(alphas=np.logspace(0.5, 3.5, 18)).fit(sc_nccf.transform(X_nccf_tr), fy)

        oof_nc_cf_m[va_i, 0] = et_nccf.predict(X_nccf_va).astype(np.float32)
        oof_nc_cf_m[va_i, 1] = svr_nccf.predict(sc_nccf.transform(X_nccf_va)).astype(np.float32)
        oof_nc_cf_m[va_i, 2] = lin_nccf.predict(sc_nccf.transform(X_nccf_va)).astype(np.float32)

        al_nccf_0 = et_nccf.predict(X_nccf_al).astype(np.float32)
        al_nccf_1 = svr_nccf.predict(sc_nccf.transform(X_nccf_al)).astype(np.float32)
        al_nccf_2 = lin_nccf.predict(sc_nccf.transform(X_nccf_al)).astype(np.float32)
        all_nc_cf_m[:, 0] += al_nccf_0 / 5.0
        all_nc_cf_m[:, 1] += al_nccf_1 / 5.0
        all_nc_cf_m[:, 2] += al_nccf_2 / 5.0
        al_nc_cf_fold = (0.45 * al_nccf_0 + 0.30 * al_nccf_1 + 0.25 * al_nccf_2).astype(np.float32)

        al_nc_bge_fold = np.zeros(N_all, dtype=np.float32)
        al_nc_csb_fold = np.zeros(N_all, dtype=np.float32)
        if all_has_bge.any():
            p0 = et_nc.predict(X_nc_al[all_has_bge]).astype(np.float32)
            p1 = svr_nc.predict(sc_nc.transform(X_nc_al[all_has_bge])).astype(np.float32)
            p2 = lgb_nc.predict(X_nc_al[all_has_bge]).astype(np.float32)
            p3 = lin_nc.predict(sc_nc.transform(X_nc_al[all_has_bge])).astype(np.float32)
            all_nc_bge_m[all_has_bge, 0] += p0 / 5.0
            all_nc_bge_m[all_has_bge, 1] += p1 / 5.0
            all_nc_bge_m[all_has_bge, 2] += p2 / 5.0
            all_nc_bge_m[all_has_bge, 3] += p3 / 5.0
            al_nc_bge_fold[all_has_bge] = (0.35 * p0 + 0.25 * p1 + 0.15 * p2 + 0.25 * p3).astype(np.float32)

            q0 = et_csb.predict(X_csb_al[all_has_bge]).astype(np.float32)
            q1 = svr_csb.predict(sc_csb.transform(X_csb_al[all_has_bge])).astype(np.float32)
            q2 = lin_csb.predict(sc_csb.transform(X_csb_al[all_has_bge])).astype(np.float32)
            all_nc_csb_m[all_has_bge, 0] += q0 / 5.0
            all_nc_csb_m[all_has_bge, 1] += q1 / 5.0
            all_nc_csb_m[all_has_bge, 2] += q2 / 5.0
            al_nc_csb_fold[all_has_bge] = (0.40 * q0 + 0.35 * q1 + 0.25 * q2).astype(np.float32)

        all_pred_mp_nc += mp_nc_clf.predict_proba(X_nc_al)[:, 1].astype(np.float32) / 5.0

        # --- v7 MISSING-AWARE GOLDEN CIRCLE TEACHERS (16-dim Circle!) ---
        if has_circle:
            tr_tcs_f = [tr_tconsts[i] for i in tr_i]
            va_tcs_f = [tr_tconsts[i] for i in va_i]
            C_tr, _ = tm.compute_fold_circle_features(circle, tr_tcs_f, fy, tr_tcs_f, is_train_self=True, fold_seed=200 + fold, tr_decs=f_decs)
            C_va, cov_va = tm.compute_fold_circle_features(circle, tr_tcs_f, fy, va_tcs_f, is_train_self=False, tr_decs=f_decs)
            C_al, cov_al = tm.compute_fold_circle_features(circle, tr_tcs_f, fy, all_tconsts, is_train_self=False, tr_decs=f_decs)
            oof_c_cov[va_i] = cov_va

            # Regime A: Full v7 Circle-16 + Fold 32M CF + BGE + Meta + Text
            X_fcb_tr = np.hstack([C_tr, X_nc_tr])
            X_fcb_va = np.hstack([C_va, X_nc_va])
            X_fcb_al = np.hstack([C_al, X_nc_al])

            et_fcb = ExtraTreesRegressor(n_estimators=400, max_depth=9, min_samples_leaf=8, max_features=0.45, random_state=442 + fold, n_jobs=-1).fit(X_fcb_tr, fy)
            sc_fcb = StandardScaler().fit(X_fcb_tr)
            sw_fcb = np.ones(X_fcb_tr.shape[1], dtype=np.float32)
            sw_fcb[:cd] = 2.8
            sw_fcb[cd:cd + 10] = 1.3
            svr_fcb = SVR(kernel="rbf", C=1.6, epsilon=0.10, gamma="scale").fit(sc_fcb.transform(X_fcb_tr) * sw_fcb, fy)
            lgb_fcb = lgb.LGBMRegressor(
                n_estimators=220, learning_rate=0.025, num_leaves=8, max_depth=3,
                min_child_samples=22, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                reg_alpha=1.5, reg_lambda=15.0, random_state=442 + fold, n_jobs=-1, verbose=-1
            ).fit(X_fcb_tr, fy)
            sc_lin_fcb = StandardScaler().fit(np.hstack([C_tr, CF_tr]))
            lin_fcb = RidgeCV(alphas=np.logspace(0.0, 3.2, 18)).fit(sc_lin_fcb.transform(np.hstack([C_tr, CF_tr])), fy)

            oof_fcb_m[va_i, 0] = et_fcb.predict(X_fcb_va).astype(np.float32)
            oof_fcb_m[va_i, 1] = svr_fcb.predict(sc_fcb.transform(X_fcb_va) * sw_fcb).astype(np.float32)
            oof_fcb_m[va_i, 2] = lgb_fcb.predict(X_fcb_va).astype(np.float32)
            oof_fcb_m[va_i, 3] = lin_fcb.predict(sc_lin_fcb.transform(np.hstack([C_va, CF_va]))).astype(np.float32)

            mp_fc_clf = lgb.LGBMClassifier(
                n_estimators=180, learning_rate=0.025, num_leaves=8, max_depth=3,
                min_child_samples=24, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                reg_alpha=1.5, reg_lambda=15.0, class_weight="balanced", random_state=542 + fold, n_jobs=-1, verbose=-1
            ).fit(X_fcb_tr, feh.astype(int))
            va_mp_fc = mp_fc_clf.predict_proba(X_fcb_va)[:, 1].astype(np.float32)

            # Regime B: v7 Circle-16 + BGE + Meta + Text (ZERO MovieLens CF — for 2024–2026!)
            X_cnb_tr = np.hstack([C_tr, X_csb_tr])
            X_cnb_va = np.hstack([C_va, X_csb_va])
            X_cnb_al = np.hstack([C_al, X_csb_al])
            et_cnb = ExtraTreesRegressor(n_estimators=350, max_depth=9, min_samples_leaf=8, max_features=0.45, random_state=642 + fold, n_jobs=-1).fit(X_cnb_tr, fy)
            sc_cnb = StandardScaler().fit(X_cnb_tr)
            sw_cnb = np.ones(X_cnb_tr.shape[1], dtype=np.float32)
            sw_cnb[:cd] = 3.0
            svr_cnb = SVR(kernel="rbf", C=1.6, epsilon=0.10, gamma="scale").fit(sc_cnb.transform(X_cnb_tr) * sw_cnb, fy)
            lgb_cnb = lgb.LGBMRegressor(
                n_estimators=200, learning_rate=0.025, num_leaves=8, max_depth=3,
                min_child_samples=22, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                reg_alpha=1.5, reg_lambda=15.0, random_state=642 + fold, n_jobs=-1, verbose=-1
            ).fit(X_cnb_tr, fy)
            lin_cnb = RidgeCV(alphas=np.logspace(0.5, 3.5, 18)).fit(sc_cnb.transform(X_cnb_tr) * sw_cnb, fy)

            oof_cnb_m[va_i, 0] = et_cnb.predict(X_cnb_va).astype(np.float32)
            oof_cnb_m[va_i, 1] = svr_cnb.predict(sc_cnb.transform(X_cnb_va) * sw_cnb).astype(np.float32)
            oof_cnb_m[va_i, 2] = lgb_cnb.predict(X_cnb_va).astype(np.float32)
            oof_cnb_m[va_i, 3] = lin_cnb.predict(sc_cnb.transform(X_cnb_va) * sw_cnb).astype(np.float32)

            # Regime B2 & B3: v7 Circle-16 WITHOUT BGE (for <6.5 IMDb / non-BGE movies rated by circle!)
            X_fcnb_tr = np.hstack([C_tr, X_nccf_tr])
            X_fcnb_va = np.hstack([C_va, X_nccf_va])
            X_fcnb_al = np.hstack([C_al, X_nccf_al])
            et_fcnb = ExtraTreesRegressor(n_estimators=350, max_depth=9, min_samples_leaf=8, max_features=0.45, random_state=742 + fold, n_jobs=-1).fit(X_fcnb_tr, fy)
            sc_fcnb = StandardScaler().fit(X_fcnb_tr)
            sw_fcnb = np.ones(X_fcnb_tr.shape[1], dtype=np.float32)
            sw_fcnb[:cd] = 2.8
            sw_fcnb[cd:cd + 10] = 1.3
            svr_fcnb = SVR(kernel="rbf", C=1.6, epsilon=0.10, gamma="scale").fit(sc_fcnb.transform(X_fcnb_tr) * sw_fcnb, fy)
            oof_fcnb_m[va_i, 0] = et_fcnb.predict(X_fcnb_va).astype(np.float32)
            oof_fcnb_m[va_i, 1] = svr_fcnb.predict(sc_fcnb.transform(X_fcnb_va) * sw_fcnb).astype(np.float32)
            oof_fcnb_m[va_i, 2] = oof_fcb_m[va_i, 3]  # CircleCF_Ridge (no BGE)

            X_cnnb_tr = np.hstack([C_tr, E_tr, tr_static[tr_i], tx_tr_sup[:, None]])
            X_cnnb_va = np.hstack([C_va, E_va, tr_static[va_i], tx_va_sup[:, None]])
            X_cnnb_al = np.hstack([C_al, E_al, all_static, tx_al_sup[:, None]])
            et_cnnb = ExtraTreesRegressor(n_estimators=300, max_depth=9, min_samples_leaf=8, max_features=0.45, random_state=842 + fold, n_jobs=-1).fit(X_cnnb_tr, fy)
            sc_cnnb = StandardScaler().fit(X_cnnb_tr)
            sw_cnnb = np.ones(X_cnnb_tr.shape[1], dtype=np.float32)
            sw_cnnb[:cd] = 3.0
            svr_cnnb = SVR(kernel="rbf", C=1.6, epsilon=0.10, gamma="scale").fit(sc_cnnb.transform(X_cnnb_tr) * sw_cnnb, fy)
            lin_cnnb = RidgeCV(alphas=np.logspace(0.5, 3.5, 18)).fit(sc_cnnb.transform(X_cnnb_tr) * sw_cnnb, fy)
            oof_cnnb_m[va_i, 0] = et_cnnb.predict(X_cnnb_va).astype(np.float32)
            oof_cnnb_m[va_i, 1] = svr_cnnb.predict(sc_cnnb.transform(X_cnnb_va) * sw_cnnb).astype(np.float32)
            oof_cnnb_m[va_i, 2] = lin_cnnb.predict(sc_cnnb.transform(X_cnnb_va) * sw_cnnb).astype(np.float32)

            oof_t1_mp[va_i] = (cov_va * va_mp_fc + (1.0 - cov_va) * va_mp_nc).astype(np.float32)

            # Score ALL ~40k movies (only run Circle models on circle-covered rows for speed!)
            has_c_al = cov_al > 0
            c_bge_mask = has_c_al & all_has_bge
            al_fc_bge_fold = np.zeros(N_all, dtype=np.float32)
            al_cn_bge_fold = np.zeros(N_all, dtype=np.float32)
            al_fc_nobge_fold = np.zeros(N_all, dtype=np.float32)
            al_cn_nobge_fold = np.zeros(N_all, dtype=np.float32)

            if has_c_al.any():
                lin_cf_al = lin_fcb.predict(sc_lin_fcb.transform(np.hstack([C_al[has_c_al], CF_al[has_c_al]]))).astype(np.float32)
                fnb0 = et_fcnb.predict(X_fcnb_al[has_c_al]).astype(np.float32)
                fnb1 = svr_fcnb.predict(sc_fcnb.transform(X_fcnb_al[has_c_al]) * sw_fcnb).astype(np.float32)
                all_fcnb_m[has_c_al, 0] += fnb0 / 5.0
                all_fcnb_m[has_c_al, 1] += fnb1 / 5.0
                all_fcnb_m[has_c_al, 2] += lin_cf_al / 5.0
                al_fc_nobge_fold[has_c_al] = (0.30 * fnb0 + 0.35 * fnb1 + 0.35 * lin_cf_al).astype(np.float32)

                cnb0 = et_cnnb.predict(X_cnnb_al[has_c_al]).astype(np.float32)
                cnb1 = svr_cnnb.predict(sc_cnnb.transform(X_cnnb_al[has_c_al]) * sw_cnnb).astype(np.float32)
                cnb2 = lin_cnnb.predict(sc_cnnb.transform(X_cnnb_al[has_c_al]) * sw_cnnb).astype(np.float32)
                all_cnnb_m[has_c_al, 0] += cnb0 / 5.0
                all_cnnb_m[has_c_al, 1] += cnb1 / 5.0
                all_cnnb_m[has_c_al, 2] += cnb2 / 5.0
                al_cn_nobge_fold[has_c_al] = (0.30 * cnb0 + 0.35 * cnb1 + 0.35 * cnb2).astype(np.float32)

            if c_bge_mask.any():
                fb0 = et_fcb.predict(X_fcb_al[c_bge_mask]).astype(np.float32)
                fb1 = svr_fcb.predict(sc_fcb.transform(X_fcb_al[c_bge_mask]) * sw_fcb).astype(np.float32)
                fb2 = lgb_fcb.predict(X_fcb_al[c_bge_mask]).astype(np.float32)
                fb3 = lin_fcb.predict(sc_lin_fcb.transform(np.hstack([C_al[c_bge_mask], CF_al[c_bge_mask]]))).astype(np.float32)
                all_fcb_m[c_bge_mask, 0] += fb0 / 5.0
                all_fcb_m[c_bge_mask, 1] += fb1 / 5.0
                all_fcb_m[c_bge_mask, 2] += fb2 / 5.0
                all_fcb_m[c_bge_mask, 3] += fb3 / 5.0
                al_fc_bge_fold[c_bge_mask] = (0.25 * fb0 + 0.25 * fb1 + 0.15 * fb2 + 0.35 * fb3).astype(np.float32)

                cb0 = et_cnb.predict(X_cnb_al[c_bge_mask]).astype(np.float32)
                cb1 = svr_cnb.predict(sc_cnb.transform(X_cnb_al[c_bge_mask]) * sw_cnb).astype(np.float32)
                cb2 = lgb_cnb.predict(X_cnb_al[c_bge_mask]).astype(np.float32)
                cb3 = lin_cnb.predict(sc_cnb.transform(X_cnb_al[c_bge_mask]) * sw_cnb).astype(np.float32)
                all_cnb_m[c_bge_mask, 0] += cb0 / 5.0
                all_cnb_m[c_bge_mask, 1] += cb1 / 5.0
                all_cnb_m[c_bge_mask, 2] += cb2 / 5.0
                all_cnb_m[c_bge_mask, 3] += cb3 / 5.0
                al_cn_bge_fold[c_bge_mask] = (0.25 * cb0 + 0.28 * cb1 + 0.15 * cb2 + 0.32 * cb3).astype(np.float32)

            al_mp_fc_fold = mp_fc_clf.predict_proba(X_fcb_al)[:, 1].astype(np.float32)
            all_pred_mp_fc += al_mp_fc_fold / 5.0

            # Fold teacher target for Tier 2 distillation (strictly trained ONLY on tr_i!)
            al_with_c_bge = al_ml_cov * al_fc_bge_fold + (1.0 - al_ml_cov) * al_cn_bge_fold
            al_no_c_bge = al_ml_cov * al_nc_bge_fold + (1.0 - al_ml_cov) * al_nc_csb_fold
            al_bge_blend = cov_al * al_with_c_bge + (1.0 - cov_al) * al_no_c_bge

            al_with_c_nobge = al_ml_cov * al_fc_nobge_fold + (1.0 - al_ml_cov) * al_cn_nobge_fold
            al_nobge_blend = cov_al * al_with_c_nobge + (1.0 - cov_al) * al_nc_cf_fold
            al_teach_y = np.where(all_has_bge, al_bge_blend, al_nobge_blend).astype(np.float32)
        else:
            oof_t1_mp[va_i] = va_mp_nc
            al_teach_y = np.where(
                all_has_bge,
                al_ml_cov * al_nc_bge_fold + (1.0 - al_ml_cov) * al_nc_csb_fold,
                al_nc_cf_fold,
            ).astype(np.float32)

        # --- TIER 2: TEACHER-DISTILLED PORTABLE JS SCORER (ZERO LEAKAGE: teacher ONLY saw tr_i!) ---
        tx_cf_model = Ridge(alpha=5.5).fit(Xtx_all[cf_dist_idx], al_teach_y[cf_dist_idx])
        tx_bge_model = Ridge(alpha=5.5).fit(Xtx_all[bge_dist_idx], al_nc_csb_fold[bge_dist_idx])

        tx_tr_cf = tx_cf_model.predict(Xtx_tr_all[tr_i]).astype(np.float32)
        tx_va_cf = tx_cf_model.predict(Xtx_tr_all[va_i]).astype(np.float32)
        tx_cf_u = tx_cf_model.predict(Xtx_all[cf_dist_idx]).astype(np.float32)

        tx_tr_bge = tx_bge_model.predict(Xtx_tr_all[tr_i]).astype(np.float32)
        tx_va_bge = tx_bge_model.predict(Xtx_tr_all[va_i]).astype(np.float32)
        tx_bge_u = tx_bge_model.predict(Xtx_all[cf_dist_idx]).astype(np.float32)

        un_res_cf = al_teach_y[cf_dist_idx] - float(al_teach_y[cf_dist_idx].mean())
        dist_tables, f_resid_nd_dist = fit_distilled_entities(tr_p, f_resid, all_parsed, un_res_cf, cf_dist_idx)

        cf_p_sub = {k: [v[i] for i in cf_dist_idx] for k, v in all_parsed.items()}
        DE_tr = score_distilled_entities(tr_p, dist_tables, is_self=True, tr_resid=f_resid, tr_resid_nd=f_resid_nd_dist)
        DE_va = score_distilled_entities(va_p, dist_tables, is_self=False)
        DE_un = score_distilled_entities(cf_p_sub, dist_tables, is_self=False)

        X_live_tr = np.column_stack([DE_tr, tr_static[tr_i][:, LIVE_STATIC_COLS], tx_tr_sup, tx_tr_cf, tx_tr_bge]).astype(np.float32)
        X_live_va = np.column_stack([DE_va, tr_static[va_i][:, LIVE_STATIC_COLS], tx_va_sup, tx_va_cf, tx_va_bge]).astype(np.float32)
        X_live_un = np.column_stack([DE_un, all_static[cf_dist_idx][:, LIVE_STATIC_COLS], tx_al_sup[cf_dist_idx], tx_cf_u, tx_bge_u]).astype(np.float32)

        sc_live = StandardScaler().fit(X_live_tr)
        Xl_tr_s = sc_live.transform(X_live_tr)
        Xl_va_s = sc_live.transform(X_live_va)
        Xl_un_s = sc_live.transform(X_live_un)

        X_comb = np.vstack([Xl_tr_s, Xl_un_s])
        y_comb = np.concatenate([fy, al_teach_y[cf_dist_idx]])
        w_comb = np.concatenate([np.ones(len(tr_i), dtype=np.float32), np.full(len(cf_dist_idx), 0.14, dtype=np.float32)])

        ridge_live = Ridge(alpha=40.0).fit(X_comb, y_comb, sample_weight=w_comb)
        oof_t2_ridge[va_i] = ridge_live.predict(Xl_va_s).astype(np.float32)

        mlp_models, y_mu_f, y_sd_f = train_portable_mlp_models(X_comb, y_comb, w_comb, n_seeds=3, epochs=42)
        oof_t2_mlp[va_i] = predict_portable_mlp(mlp_models, y_mu_f, y_sd_f, Xl_va_s)
        oof_t2_blend[va_i] = 0.35 * oof_t2_ridge[va_i] + 0.65 * oof_t2_mlp[va_i]

        X_deg = X_live_va.copy()
        X_deg[:, 3] = 0.0
        X_deg[:, 5] = 0.0
        X_deg[:, 11] = X_deg[:, 8]
        X_deg[:, 12] = X_deg[:, 10]
        X_deg[:, 13] = 0.0
        X_deg[:, 15] = 0.0
        X_deg[:, 16] = 0.0
        X_deg_s = sc_live.transform(X_deg)
        oof_t2_degraded[va_i] = (0.35 * ridge_live.predict(X_deg_s) + 0.65 * predict_portable_mlp(mlp_models, y_mu_f, y_sd_f, X_deg_s)).astype(np.float32)

        print(f"  Fold {fold+1}/5 done in {time.time()-tf:.1f}s (total {time.time()-t_cv:.1f}s)", flush=True)

    # ==========================================================================
    # Fit Optimal Simplex Weights & Exact Per-Regime OLS Calibration on OOF!
    # ==========================================================================
    tr_ml_cov = np.clip(tr_df["ml_count"].to_numpy(dtype=np.float32) / 40.0, 0.0, 1.0)

    def stack_and_cal(OOF_m: np.ndarray, ALL_m: np.ndarray, label_w: str):
        w = tm.fit_simplex_stacker(OOF_m, y_raw, l2=0.008)
        oof_r = (OOF_m @ w).astype(np.float32)
        b, a = tm.fit_ols_cal(oof_r, y_raw)
        oof_c = np.clip(a + b * oof_r, 0.5, 4.95).astype(np.float32)
        all_r = (ALL_m @ w).astype(np.float32)
        all_c = np.clip(a + b * all_r, 0.5, 4.95).astype(np.float32)
        print(f"  [stack] {label_w:12s}: w={[round(float(x), 3) for x in w]} | OLS b={b:.3f} a={a:+.3f}", flush=True)
        return oof_c, all_c, w

    print("\n=== OPTIMAL SIMPLEX WEIGHTS & PER-REGIME OLS CALIBRATION ===", flush=True)
    oof_nc_bge_c, all_nc_bge_c, _ = stack_and_cal(oof_nc_bge_m, all_nc_bge_m, "NC+BGE")
    oof_nc_csb_c, all_nc_csb_c, _ = stack_and_cal(oof_nc_csb_m, all_nc_csb_m, "CS+BGE")
    oof_nc_cf_c, all_nc_cf_c, _ = stack_and_cal(oof_nc_cf_m, all_nc_cf_m, "NC-NoBGE")

    oof_v5_cal = (tr_ml_cov * oof_nc_bge_c + (1.0 - tr_ml_cov) * oof_nc_csb_c).astype(np.float32)

    if has_circle:
        oof_fcb_c, all_fcb_c, _ = stack_and_cal(oof_fcb_m, all_fcb_m, "FC+BGE")
        oof_cnb_c, all_cnb_c, _ = stack_and_cal(oof_cnb_m, all_cnb_m, "CN+BGE")
        oof_fcnb_c, all_fcnb_c, _ = stack_and_cal(oof_fcnb_m, all_fcnb_m, "FC-NoBGE")
        oof_cnnb_c, all_cnnb_c, _ = stack_and_cal(oof_cnnb_m, all_cnnb_m, "CN-NoBGE")

        oof_with_c_bge = tr_ml_cov * oof_fcb_c + (1.0 - tr_ml_cov) * oof_cnb_c
        oof_t1_ols = (oof_c_cov * oof_with_c_bge + (1.0 - oof_c_cov) * oof_v5_cal).astype(np.float32)

        oof_with_c_nb = tr_ml_cov * oof_fcnb_c + (1.0 - tr_ml_cov) * oof_cnnb_c
        oof_t1nb_ols = (oof_c_cov * oof_with_c_nb + (1.0 - oof_c_cov) * oof_nc_cf_c).astype(np.float32)
    else:
        oof_t1_ols = oof_v5_cal
        oof_t1nb_ols = oof_nc_cf_c

    # Confidence-gated mild variance restoration (+10% spread ONLY on high-certainty circle/CF movies; zero on cold-start!)
    tr_conf = np.clip(0.85 * oof_c_cov + 0.45 * tr_ml_cov, 0.0, 1.0)
    SPREAD_BOOST = 0.10
    oof_t1_cal = np.clip(global_mean + (oof_t1_ols - global_mean) * (1.0 + SPREAD_BOOST * tr_conf), 0.5, 4.95).astype(np.float32)
    oof_t1nb_cal = np.clip(global_mean + (oof_t1nb_ols - global_mean) * (1.0 + SPREAD_BOOST * tr_conf), 0.5, 4.95).astype(np.float32)

    t2_slope, t2_int = tm.fit_ols_cal(oof_t2_blend, y_raw)
    oof_t2_cal = np.clip(t2_slope * oof_t2_blend + t2_int, 0.5, 5.0).astype(np.float32)
    oof_t2_deg_cal = np.clip(t2_slope * oof_t2_degraded + t2_int, 0.5, 5.0).astype(np.float32)

    print("\n=== STRICT 5-FOLD ZERO-LEAKAGE ACCURACY AUDIT (v3) ===", flush=True)
    m_v5 = eval_accuracy(y_raw, oof_v5_cal, tr_years, "No-Circle Baseline (v7 CF)")
    m_t1_ols = eval_accuracy(y_raw, oof_t1_ols, tr_years, "Tier 1 v3 OLS (Circle+BGE+CF)")
    m_t1 = eval_accuracy(y_raw, oof_t1_cal, tr_years, "Tier 1 v3 Live (Conf-Gated)")
    m_t1cf = eval_accuracy(y_raw, oof_t1nb_cal, tr_years, "Tier 1b v3 (Non-BGE films)")
    eval_accuracy(y_raw, oof_t2_ridge, tr_years, "Tier 2 Raw: Distilled JS-Ridge")
    eval_accuracy(y_raw, oof_t2_mlp, tr_years, "Tier 2 Raw: Distilled JS-MLP")
    m_t2 = eval_accuracy(y_raw, oof_t2_cal, tr_years, "Tier 2 Cal: Portable JS Blend")
    m_t2deg = eval_accuracy(y_raw, oof_t2_deg_cal, tr_years, "Tier 2 Degraded (No TMDB)")

    print_calibration(y_raw, oof_v5_cal, "No-Circle Baseline (v7 CF)")
    print_calibration(y_raw, oof_t1_ols, "Tier 1 v3 OLS (Pure MSE)")
    print_calibration(y_raw, oof_t1_cal, "Tier 1 v3 Live (Conf-Gated)")
    print_calibration(y_raw, oof_t2_cal, "Tier 2 Portable JS (Calibrated)")

    # ==========================================================================
    # Build Final Tier 1 Scores Table for ALL Movies + Full Tier 2 Portable JS
    # ==========================================================================
    print(f"\n[export] Computing final Tier 1 scores for all {len(all_df):,} movies + fitting full Tier 2 portable JS scorer...", flush=True)
    all_circle_disp = tm.compute_full_circle_display(circle, tr_tconsts, y_raw, all_tconsts, tr_decs=tr_decades)
    all_ml_cov = np.clip(all_df["ml_count"].to_numpy(dtype=np.float32) / 40.0, 0.0, 1.0)
    all_c_cov = all_circle_disp["cov"]

    all_nc_bge_ols = (all_ml_cov * all_nc_bge_c + (1.0 - all_ml_cov) * all_nc_csb_c).astype(np.float32)
    all_nc_cf_ols = all_nc_cf_c

    if has_circle:
        all_with_c_bge = all_ml_cov * all_fcb_c + (1.0 - all_ml_cov) * all_cnb_c
        all_t1_bge_ols = (all_c_cov * all_with_c_bge + (1.0 - all_c_cov) * all_nc_bge_ols).astype(np.float32)

        all_with_c_nobge = all_ml_cov * all_fcnb_c + (1.0 - all_ml_cov) * all_cnnb_c
        all_t1_nb_ols = (all_c_cov * all_with_c_nobge + (1.0 - all_c_cov) * all_nc_cf_ols).astype(np.float32)

        all_t1_ols = np.where(all_has_bge, all_t1_bge_ols, all_t1_nb_ols).astype(np.float32)
        all_conf = np.clip(0.85 * all_c_cov + 0.45 * all_ml_cov, 0.0, 1.0)
        all_t1_final = np.clip(
            global_mean + (all_t1_ols - global_mean) * (1.0 + SPREAD_BOOST * all_conf),
            0.5,
            4.95,
        ).astype(np.float32)
        all_pred_mp = np.clip(all_c_cov * all_pred_mp_fc + (1.0 - all_c_cov) * all_pred_mp_nc, 0.0, 1.0)
    else:
        all_t1_final = np.where(all_has_bge, all_nc_bge_ols, all_nc_cf_ols).astype(np.float32)
        all_pred_mp = np.clip(all_pred_mp_nc, 0.0, 1.0)

    # Also compute final full-data Tier 2 Portable JS Scorer
    dec_means_full = {
        d: (float(y_raw[tr_decades == d].mean()) if (tr_decades == d).sum() >= 5 else global_mean)
        for d in ("classic", "1980s", "1990s", "2000s", "2010s", "2020s")
    }
    full_resid = (y_raw - np.array([dec_means_full[d] for d in tr_decades], dtype=np.float32)).astype(np.float32)

    tx_sup_final = RidgeCV(alphas=np.logspace(-0.5, 2.5, 12)).fit(Xtx_tr_all, y_raw)
    tx_cf_final = Ridge(alpha=5.5).fit(Xtx_all[cf_dist_idx], all_t1_final[cf_dist_idx])
    tx_bge_final = Ridge(alpha=5.5).fit(Xtx_all[bge_dist_idx], all_nc_csb_c[bge_dist_idx])

    combined_imp = (
        np.abs(tx_sup_final.coef_) / max(float(np.std(tx_sup_final.coef_)), 1e-6)
        + np.abs(tx_cf_final.coef_) / max(float(np.std(tx_cf_final.coef_)), 1e-6)
        + np.abs(tx_bge_final.coef_) / max(float(np.std(tx_bge_final.coef_)), 1e-6)
    )
    keep_v = np.argsort(-combined_imp)[:1200]
    feat_names = vec.get_feature_names_out()
    kept_vocab = {feat_names[j]: i for i, j in enumerate(keep_v)}

    vec_pruned = TfidfVectorizer(
        token_pattern=r"[a-z]{2,}",
        lowercase=True,
        stop_words=STOP_WORDS,
        ngram_range=(1, 2),
        vocabulary=kept_vocab,
        sublinear_tf=True,
        norm="l2",
        smooth_idf=True,
    )
    vec_pruned.fit(tr_texts + all_texts)
    Xp_tr = vec_pruned.transform(tr_texts)
    Xp_all = vec_pruned.transform(all_texts)

    tx_sup_p = RidgeCV(alphas=np.logspace(-0.5, 2.5, 12)).fit(Xp_tr, y_raw)
    tx_cf_p = Ridge(alpha=5.5).fit(Xp_all[cf_dist_idx], all_t1_final[cf_dist_idx])
    tx_bge_p = Ridge(alpha=5.5).fit(Xp_all[bge_dist_idx], all_nc_csb_c[bge_dist_idx])

    tx_sup_tr_p = np.full(N_tr, global_mean, dtype=np.float32)
    for itr, iva in skf.split(tr_df, strata):
        m_i = RidgeCV(alphas=np.logspace(-0.5, 2.5, 10)).fit(Xp_tr[itr], y_raw[itr])
        tx_sup_tr_p[iva] = m_i.predict(Xp_tr[iva]).astype(np.float32)

    un_res_full = all_t1_final[cf_dist_idx] - float(all_t1_final[cf_dist_idx].mean())
    final_dist_tables, full_resid_nd = fit_distilled_entities(tr_parsed, full_resid, all_parsed, un_res_full, cf_dist_idx)

    ent_caps = {
        "directors": (2400, 0.045),
        "writers": (1400, 0.050),
        "cinematographers": (700, 0.050),
        "cast": (2200, 0.045),
        "production_companies": (800, 0.045),
        "production_countries": (100, 0.015),
        "original_language": (60, 0.015),
    }
    pruned_tables: dict[str, dict[str, tuple[float, float]]] = {}
    exported_entities: dict[str, dict[str, float]] = {}
    for col, (cap, min_abs) in ent_caps.items():
        items = [(k, v) for k, v in final_dist_tables[col].items() if abs(v[0]) >= min_abs]
        items.sort(key=lambda kv: -(abs(kv[1][0]) * math.log1p(kv[1][1])))
        kept = items[:cap]
        pruned_tables[col] = dict(kept)
        exported_entities[col] = {k: round(v[0], 3) for k, v in kept}

    cf_p_full = {k: [v[i] for i in cf_dist_idx] for k, v in all_parsed.items()}
    DE_tr_f = score_distilled_entities(tr_parsed, pruned_tables, is_self=True, tr_resid=full_resid, tr_resid_nd=full_resid_nd)
    DE_un_f = score_distilled_entities(cf_p_full, pruned_tables, is_self=False)

    X_live_tr_f = np.column_stack([
        DE_tr_f, tr_static[:, LIVE_STATIC_COLS],
        tx_sup_tr_p, tx_cf_p.predict(Xp_tr), tx_bge_p.predict(Xp_tr),
    ]).astype(np.float32)
    X_live_un_f = np.column_stack([
        DE_un_f, all_static[cf_dist_idx][:, LIVE_STATIC_COLS],
        tx_sup_p.predict(Xp_all[cf_dist_idx]), tx_cf_p.predict(Xp_all[cf_dist_idx]), tx_bge_p.predict(Xp_all[cf_dist_idx]),
    ]).astype(np.float32)

    sc_final = StandardScaler().fit(X_live_tr_f)
    Xl_tr_fs = sc_final.transform(X_live_tr_f)
    Xl_un_fs = sc_final.transform(X_live_un_f)

    X_comb_f = np.vstack([Xl_tr_fs, Xl_un_fs])
    y_comb_f = np.concatenate([y_raw, all_t1_final[cf_dist_idx]])
    w_comb_f = np.concatenate([np.ones(N_tr, dtype=np.float32), np.full(len(cf_dist_idx), 0.14, dtype=np.float32)])

    ridge_final = Ridge(alpha=40.0).fit(X_comb_f, y_comb_f, sample_weight=w_comb_f)
    mlp_final, y_mu_fin, y_sd_fin = train_portable_mlp_models(X_comb_f, y_comb_f, w_comb_f, n_seeds=3, epochs=45)

    # Smooth fallback for non-BGE, non-ML, non-circle movies in all_df
    no_cf_no_bge = (~all_has_bge) & (all_df["ml_count"].to_numpy(dtype=np.int32) == 0) & (all_circle_disp["count"] == 0)
    if no_cf_no_bge.any():
        nc_idx = np.where(no_cf_no_bge)[0]
        nc_p = {k: [v[i] for i in nc_idx] for k, v in all_parsed.items()}
        DE_nc = score_distilled_entities(nc_p, pruned_tables, is_self=False)
        X_nc = np.column_stack([
            DE_nc, all_static[nc_idx][:, LIVE_STATIC_COLS],
            tx_sup_p.predict(Xp_all[nc_idx]), tx_cf_p.predict(Xp_all[nc_idx]), tx_bge_p.predict(Xp_all[nc_idx]),
        ]).astype(np.float32)
        X_nc_s = sc_final.transform(X_nc)
        nc_pred_raw = 0.35 * ridge_final.predict(X_nc_s) + 0.65 * predict_portable_mlp(mlp_final, y_mu_fin, y_sd_fin, X_nc_s)
        all_t1_final[nc_idx] = np.clip(t2_slope * nc_pred_raw + t2_int, 0.5, 4.95).astype(np.float32)

    # Print catalog rating distribution to confirm ratings are lively & well-spread!
    cat_tiers = to_tier(all_t1_final)
    print(
        f"\n[dist] Catalog ({len(all_t1_final):,} movies): mean={float(all_t1_final.mean()):.2f} std={float(all_t1_final.std()):.2f} "
        f"| p10={float(np.quantile(all_t1_final, 0.10)):.2f} p90={float(np.quantile(all_t1_final, 0.90)):.2f} "
        f"| tiers=" + ", ".join(f"{TIER_NAMES[k]}:{int((cat_tiers==k).sum())}" for k in range(5)),
        flush=True,
    )

    # ==========================================================================
    # Pack Compact Scores Table (Tier 1) + Circle Badges (`c`) + Portable JS (Tier 2)
    # ==========================================================================
    scores_map: dict[str, int] = {}
    twins_map: dict[str, list[int]] = {}
    circle_map: dict[str, list[int]] = {}

    all_mp_pct = np.clip(np.round(all_pred_mp * 100.0), 0, 99).astype(np.int32)
    all_pred_100 = np.clip(np.round(all_t1_final * 100.0), 50, 495).astype(np.int32)
    all_tw_cnt = all_df["twin_count"].to_numpy(dtype=np.int32)
    all_tw_love = np.clip(np.round(all_df["twin_love_raw"].to_numpy(dtype=np.float32)), 0, 100).astype(np.int32)
    all_c_cnt = all_circle_disp["count"]
    all_c_avg10 = np.clip(np.round(all_circle_disp["avg"] * 10.0), 5, 50).astype(np.int32)

    for i, tc in enumerate(all_tconsts):
        if not tc.startswith("tt"):
            continue
        num_key = str(int(tc[2:]))
        scores_map[num_key] = int(all_pred_100[i]) * 100 + int(all_mp_pct[i])
        if all_tw_cnt[i] >= 8:
            twins_map[num_key] = [int(all_tw_cnt[i]), int(all_tw_love[i])]
        if all_c_cnt[i] >= 2:
            circle_map[num_key] = [int(all_c_cnt[i]), int(all_c_avg10[i])]

    vocab_out: dict[str, list[float]] = {}
    idf_arr = vec_pruned.idf_
    for term, col_i in kept_vocab.items():
        vocab_out[term] = [
            round(float(idf_arr[col_i]), 3),
            round(float(tx_sup_p.coef_[col_i]), 4),
            round(float(tx_cf_p.coef_[col_i]), 4),
            round(float(tx_bge_p.coef_[col_i]), 4),
        ]

    payload = {
        "version": 3 if has_circle else 1,
        "user": profile["user"],
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tiers": TIER_EDGES,
        "stats": {
            "scoredMovies": len(scores_map),
            "twinMovies": len(twins_map),
            "circleMovies": len(circle_map),
            "followingActiveRaters": all_circle_disp["active_raters"],
            "v5BaselineCv": m_v5,
            "tier1OlsCv": m_t1_ols,
            "tier1Cv": m_t1,
            "tier1NonBgeCv": m_t1cf,
            "tier2LiveCv": m_t2,
            "tier2NoTmdbCv": m_t2deg,
        },
        "s": scores_map,
        "tw": twins_map,
        "c": circle_map,
        "live": {
            "genres": tm.GENRE_LIST,
            "stopWords": STOP_WORDS,
            "globalMean": round(global_mean, 4),
            "calSlope": round(t2_slope, 4),
            "calIntercept": round(t2_int, 4),
            "blend": {"ridge": 0.35, "mlp": 0.65},
            "scaler": {
                "mean": [round(float(v), 4) for v in sc_final.mean_],
                "std": [round(float(v), 4) for v in sc_final.scale_],
            },
            "ridge": {
                "intercept": round(float(ridge_final.intercept_), 4),
                "coef": [round(float(v), 4) for v in ridge_final.coef_],
            },
            "mlp": export_mlp_weights(mlp_final, y_mu_fin, y_sd_fin),
            "text": {
                "bSup": round(float(tx_sup_p.intercept_), 4),
                "bCf": round(float(tx_cf_p.intercept_), 4),
                "bBge": round(float(tx_bge_p.intercept_), 4),
                "v": vocab_out,
            },
            "entities": exported_entities,
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    size_kb = os.path.getsize(args.out) / 1024.0
    print(f"\n[done] Wrote v3 live predictor bundle -> {args.out} ({size_kb:.1f} KB, circleMovies={len(circle_map):,}) in {time.time()-t0:.1f}s", flush=True)

    # ==========================================================================
    # Famous-Movie + Circle-Loved Auteur + 2024–2026 Modern Sanity Audit!
    # ==========================================================================
    print("\n=== FAMOUS, CIRCLE-LOVED AUTEUR & 2024–2026 MODERN SANITY AUDIT (TIER 1 vs TIER 2 LIVE JS) ===", flush=True)
    check_titles = [
        ("La Dolce Vita", 1960),
        ("Persona", 1966),
        ("Seven Samurai", 1954),
        ("Three Colors: Red", 1994),
        ("Sátántangó", 1994),
        ("The Puppetmaster", 1993),
        ("Pulse", 2001),
        ("The Turin Horse", 2011),
        ("Goodbye to Language", 2014),
        ("Poetry", 2010),
        ("Paterson", 2016),
        ("Close Your Eyes", 2023),
        ("The Shrouds", 2024),
        ("It's Not Me", 2024),
        ("Anora", 2024),
        ("The Brutalist", 2024),
        ("Flow", 2024),
        ("Sentimental Value", 2025),
        ("Sinners", 2025),
        ("The Secret Agent", 2025),
        ("No Other Choice", 2025),
        ("Fireworks", 2023),
        ("Bob Trevino Likes It", 2024),
        ("City of God", 2002),
        ("Spider-Man: No Way Home", 2021),
        ("Fast X", 2023),
        ("Morbius", 2022),
        ("Madame Web", 2024),
        ("Transformers: The Last Knight", 2017),
        ("Fifty Shades of Grey", 2015),
        ("John Wick: Chapter 4", 2023),
    ]
    all_ty = {(row.title.lower(), int(row.year)): idx for idx, row in enumerate(all_df[["title", "year"]].itertuples(index=False))}
    for t_name, t_yr in check_titles:
        idx = all_ty.get((t_name.lower(), t_yr))
        if idx is None:
            continue
        row = all_df.iloc[idx]
        p1 = float(all_t1_final[idx])
        t1_lbl = TIER_NAMES[int(to_tier(np.array([p1]))[0])]
        cc = int(all_c_cnt[idx])
        ca = float(all_circle_disp["avg"][idx])
        c_str = f"circle={cc}({ca:.1f}★)" if cc >= 2 else "circle=0"
        p_one = {k: [v[idx]] for k, v in all_parsed.items()}
        DE_one = score_distilled_entities(p_one, pruned_tables, is_self=False)
        X_one = np.column_stack([
            DE_one, all_static[idx:idx + 1, LIVE_STATIC_COLS],
            tx_sup_p.predict(Xp_all[idx:idx + 1]), tx_cf_p.predict(Xp_all[idx:idx + 1]), tx_bge_p.predict(Xp_all[idx:idx + 1]),
        ]).astype(np.float32)
        X_one_s = sc_final.transform(X_one)
        p2_raw = float(0.35 * ridge_final.predict(X_one_s)[0] + 0.65 * predict_portable_mlp(mlp_final, y_mu_fin, y_sd_fin, X_one_s)[0])
        p2 = float(np.clip(t2_slope * p2_raw + t2_int, 0.5, 4.95))
        t2_lbl = TIER_NAMES[int(to_tier(np.array([p2]))[0])]
        print(
            f"  {t_name:32s} ({t_yr}) IMDb={row['imdbRating']:.1f} {c_str:14s} | "
            f"Tier1={p1:.2f}★ [{t1_lbl:11s}] | Tier2={p2:.2f}★ [{t2_lbl:11s}]",
            flush=True,
        )


if __name__ == "__main__":
    main()

