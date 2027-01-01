#!/usr/bin/env python3
"""
Cinephile Neural Recommender v6 — Offline Multi-Modal + Letterboxd Circle Training & Curation Pipeline.

Upgrades over v5:
  - Integrates ratings & likes from the user's Letterboxd following circle (strictly leak-free
    fold-aware user-taste weighting, broad/elite taste-twin z-scores, love/hate/like consensus,
    and inner-OOF multivariate Circle Ridge).
  - 3-Regime Availability-Aware Stacking:
      (1) Full Circle + 32M CF + BGE-384 + Auteur/Craft
      (2) Circle + BGE-384 + Auteur/Craft (Zero MovieLens CF — unlocks 2024–2026 & world cinema!)
      (3) No-Circle v5 Fallback (Full 32M CF + Cold-Start Neural — zero degradation when circle=0)
  - All v5 foundations retained: unified 1920–2026 IMDb+TMDB+MovieLens universe, BAAI/bge-small-en-v1.5
    384-dim embeddings, 32M EASE^R + SVD-64 + 400 MovieLens Twins, multi-modal CinephileNet + SVR +
    ExtraTrees + LightGBM, era-balanced 6-mood + 6-decade curation with bilingual reasons.

Usage:
  /tmp/ml_work/venv/bin/python scripts/train_neural_model.py \\
    --profile letterboxd/reza_mohammadi.json \\
    --following letterboxd/reza_mohammadi_following.json \\
    --rss /tmp/ml_work/data/letterboxd_rss.xml \\
    --data-dir /tmp/ml_work/data \\
    --cache-dir /tmp/ml_work/cache \\
    --out letterboxd/reza_mohammadi_model.json
"""

from __future__ import annotations

import argparse
import collections
import glob
import gzip
import hashlib
import json
import math
import os

# Prevent OpenBLAS/OpenMP/PyTorch thread contention on multi-model CV
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import re
import time
import unicodedata
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.sparse.linalg import svds
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# 1. Normalization, Spelling & Tag Hygiene Constants
# ==============================================================================

UK_TO_US = {
    "colours": "colors",
    "colour": "color",
    "neighbours": "neighbors",
    "neighbour": "neighbor",
    "favourites": "favorites",
    "favourite": "favorite",
    "favours": "favors",
    "favour": "favor",
    "humour": "humor",
    "behaviour": "behavior",
    "behaviours": "behaviors",
    "theatre": "theater",
    "theatres": "theaters",
    "centre": "center",
    "centres": "centers",
    "travelling": "traveling",
    "travelled": "traveled",
    "catalogue": "catalog",
    "dialogue": "dialog",
    "grey": "gray",
    "honour": "honor",
    "labour": "labor",
    "flavour": "flavor",
    "harbour": "harbor",
    "rumour": "rumor",
    "armour": "armor",
    "defence": "defense",
    "offence": "offense",
    "licence": "license",
    "realise": "realize",
    "recognise": "recognize",
    "apologise": "apologize",
    "memorise": "memorize",
    "dr": "drive",
}

LEADING_ARTICLES = ("the ", "a ", "an ", "le ", "la ", "les ", "l ", "il ", "el ", "der ", "die ", "das ")

INDIAN_LANGS = {"hi", "ta", "te", "ml", "kn", "bn", "mr", "pa", "gu", "or", "as", "ur", "si", "ne", "bh"}

MAJOR_INTL_REGIONS = {
    "US", "GB", "FR", "DE", "IT", "JP", "KR", "ES", "SE", "DK", "NO", "FI", "PL", "NL",
    "BE", "CH", "AT", "CA", "AU", "NZ", "IE", "PT", "GR", "CZ", "HU", "RO", "TR", "IR",
    "MX", "BR", "AR", "CL", "CO", "TW", "HK", "CN", "RU", "IL", "XWW",
}

MAJOR_CINEMA_LANGS = {
    "en", "fr", "it", "de", "es", "ja", "ko", "fa", "sv", "da", "no", "fi", "pl", "ro",
    "tr", "el", "pt", "nl", "ru", "zh", "cn", "hu", "cs", "ar", "he", "uk", "sr", "hr",
    "bs", "is", "ga", "cy", "ca", "eu", "gl", "et", "lv", "lt", "sk", "sl", "ka", "hy",
    "th", "vi", "id", "tl", "mn", "xx",
}

LANG_TO_COUNTRY = {
    "fr": "France", "it": "Italy", "ja": "Japan", "ko": "South Korea", "es": "Spain",
    "de": "Germany", "fa": "Iran", "sv": "Sweden", "da": "Denmark", "no": "Norway",
    "fi": "Finland", "pl": "Poland", "ro": "Romania", "tr": "Turkey", "el": "Greece",
    "pt": "Brazil", "nl": "Netherlands", "ru": "Russia", "zh": "China", "cn": "China",
    "hu": "Hungary", "cs": "Czech Republic", "uk": "Ukraine", "sr": "Serbia",
    "th": "Thailand", "vi": "Vietnam", "is": "Iceland", "id": "Indonesia",
    "he": "Israel", "ar": "Arab Cinema", "ka": "Georgia",
}

JUNK_STUDIOS = (
    "hallmark", "lifetime television", "crown media", "pure flix", "pinnacle peak",
    "the asylum", "marvista", "reel one", "johnson production", "front street pictures",
    "pixl", "great american family", "up entertainment", "incendo", "brainstorm media",
    "cartel pictures", "hybrid", "synthetic cinema", "basset hound", "museum of modern",
    "wwe studios", "tyler perry", "affirm films", "kingdom story", "angel studios",
    "dailywire", "faith", "christian", "disney channel", "nickelodeon movies",
)

JUNK_TITLE_PATTERNS = re.compile(
    r"(?i)\b(christmas|stand[- ]up|live at |in concert|world tour|making of|behind the scenes|"
    r"live from|comedy special|tribute to|anniversary special|national theatre live|"
    r"metropolitan opera|royal opera|nt live|mtv unplugged|"
    r"demon slayer|attack on titan|chainsaw man|jujutsu kaisen|solo leveling|bleach:|"
    r"rascal does not dream|haruhi suzumiya|violet evergarden|mugen train|infinity castle|"
    r"reawakening|\w+\s+arc)\b"
)

SEQUEL_PATTERN = re.compile(
    r"(?i)(:\s*part\s+(two|three|four|five|2|3|4|5|ii|iii|iv)\b|"
    r"\bpart\s+(two|three|four|2|3|4|ii|iii)\b|"
    r"\bchapter\s+(two|three|four|2|3|4)\b|"
    r"\b3\.0\+1\.0\b|\b2\.0\b|\bvol\.\s*[2-9]\b|"
    r"\s+(2|3|4|5|ii|iii|iv|v)$)"
)

# MovieLens Tag Genome non-cinematic / personal / disc / list / meta tags to exclude completely.
JUNK_GENOME_EXACT = {
    "bd-r", "perrot library", "in netflix queue", "netflix", "dvd", "bluray", "blu-ray",
    "vhs", "betamax", "tivo", "clv", "owned", "criterion", "criterion collection",
    "to see", "watched", "library", "library vhs", "mine", "too long", "overrated",
    "underrated", "boring", "bad", "good", "great", "predictable", "cliche", "cliches",
    "sequel", "remake", "franchise", "pg-13", "r-rated", "classic", "must see",
    "masterpiece", "favorite", "best", "worst", "amazing", "awesome", "stupid",
    "terrible", "horrible", "waste of time", "sleepy", "overhyped", "pretentious",
    "not funny", "so bad it's funny", "cult", "guilty pleasure", "highly quotable",
    "quotable", "great movie", "good movie", "bad movie", "very good", "excellent",
    "entertaining", "interesting", "fun", "funny", "great soundtrack", "good soundtrack",
    "great acting", "good acting", "bad acting", "great ending", "bad ending",
    "great cinematography", "beautiful", "imdb top 250", "afi 100", "1001 movies",
    "national film registry", "oscar", "oscars", "academy award", "golden globe",
    "bafta", "nudity (topless)", "nudity (full frontal)", "nudity (rear)",
    "nudity (brief)", "nudity (topless - brief)", "nudity (topless - notable)",
    "nudity (full frontal - brief)", "nudity (full frontal - notable)", "nudity",
    "female nudity", "male nudity", "breast", "breasts", "sexy", "hot", "chick flick",
    "guy movie", "date movie", "popcorn movie", "blockbuster", "hollywood",
    "hollywood movie", "big budget", "low budget", "indie", "independent",
    "foreign", "foreign language", "subtitles", "subtitled", "non-english",
    "1920s", "1930s", "1940s", "1950s", "1960s", "1970s", "1980s", "1990s", "2000s",
    "based on a book", "based on book", "based on novel", "adapted from:book",
    "based on a true story", "true story", "based on a play", "based on play",
    "long", "short", "slow", "fast paced", "slow paced", "slow-paced",
    "tumey's dvds", "erlend's dvds", "r", "pg", "g", "nc-17", "unrated",
    "cigarette smoking", "smoking", "alcohol", "drinking", "drugs",
    "dog", "cat", "horse", "animal", "animals", "birds", "car", "cars", "train",
    "trains", "airplane", "boat", "ship", "gun", "guns", "sword", "knife",
    "oscar (best picture)", "oscar (best director)", "oscar (best actor)",
    "oscar (best actress)", "oscar (best supporting actor)", "oscar (best supporting actress)",
    "oscar (best cinematography)", "oscar (best foreign language film)",
    "oscar (best writing - screenplay written directly for the screen)",
    "oscar (best screenplay)", "oscar winner", "oscar nominee",
}

JUNK_GENOME_SUBSTR = (
    "library", "netflix", "dvd", "blu-ray", "bluray", "bd-r", "vhs", "betamax",
    "tivo", "clv", "nudity", "oscar (", "afi ", "imdb ", "1001 ", "tumey", "erlend",
    "queue", "owned", "watched", "to see", "best ", "worst ", "great ", "bad ",
    "good ", "stupid", "boring", "overrated", "underrated", "adapted from:",
    "franchise", "sequel", "remake", "based on ", "criterion", "golden globe",
)

BAD_GENRES = {"Short", "Reality-TV", "Game-Show", "Talk-Show", "News", "Adult"}


def strip_accents(s: str) -> str:
    if not s:
        return ""
    return "".join(
        c for c in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(c)
    )


def norm_title(s: str, unify_spelling: bool = True) -> str:
    if not s:
        return ""
    t = strip_accents(str(s)).lower()
    t = re.sub(r"\s*[\(\[]\s*(?:18|19|20)\d{2}\s*[\)\]]\s*$", "", t)
    t = t.replace("&amp;", " and ").replace("&", " and ")
    t = re.sub(r"['’‘`´]s\b", "s", t)
    t = re.sub(r"['’‘`\"“”´]", "", t)
    t = re.sub(r"[^a-z0-9\u0600-\u06ff]+", " ", t).strip()
    if unify_spelling and t:
        toks = t.split()
        t = " ".join(UK_TO_US.get(w, w) for w in toks)
    return t


def norm_title_no_art(s: str) -> str:
    t = norm_title(s)
    for art in LEADING_ARTICLES:
        if t.startswith(art) and len(t) > len(art) + 1:
            return t[len(art):].strip()
    return t


def is_clean_tag(tag: str) -> bool:
    t = str(tag or "").strip().lower()
    if not t or len(t) < 3 or len(t) > 32:
        return False
    if t in JUNK_GENOME_EXACT:
        return False
    for sub in JUNK_GENOME_SUBSTR:
        if sub in t:
            return False
    if re.match(r"^\d+s?$", t):
        return False
    return True


def decade_bucket(year: int) -> str:
    if year >= 2020:
        return "2020s"
    if year >= 2010:
        return "2010s"
    if year >= 2000:
        return "2000s"
    if year >= 1990:
        return "1990s"
    if year >= 1980:
        return "1980s"
    return "classic"


def era7_bucket(year: int) -> str:
    if year >= 2020:
        return "2020s"
    if year >= 2010:
        return "2010s"
    if year >= 2000:
        return "2000s"
    if year >= 1990:
        return "1990s"
    if year >= 1980:
        return "1980s"
    if year >= 1970:
        return "1970s"
    return "pre1970"


# ==============================================================================
# 2. Data Loading & Unified 1920–2026 Movie Universe
# ==============================================================================

def load_user_profile(profile_path: str, rss_path: str | None) -> dict[str, Any]:
    with open(profile_path, "r", encoding="utf-8") as f:
        prof = json.load(f)

    ratings_map: dict[tuple[str, int], dict[str, Any]] = {}
    for r in prof.get("ratings", []):
        title = str(r.get("title") or "").strip()
        if not title:
            continue
        yr = int(r["year"]) if r.get("year") else 0
        key = (norm_title(title), yr)
        ratings_map[key] = {
            "title": title,
            "year": yr,
            "rating": float(r["rating"]) if isinstance(r.get("rating"), (int, float)) else None,
            "liked": bool(r.get("liked", False)),
            "rewatch": False,
            "tmdbId": None,
        }

    # Merge live Letterboxd RSS if provided
    rss_added = 0
    if rss_path and os.path.exists(rss_path):
        try:
            tree = ET.parse(rss_path)
            ns = {"lbx": "https://letterboxd.com", "tmdb": "https://themoviedb.org"}
            for it in tree.findall(".//item"):
                t = (it.findtext("lbx:filmTitle", namespaces=ns) or "").strip()
                if not t:
                    continue
                ys = it.findtext("lbx:filmYear", namespaces=ns) or ""
                yr = int(ys) if ys.isdigit() else 0
                rs = it.findtext("lbx:memberRating", namespaces=ns) or ""
                rating = float(rs) if rs else None
                liked = (it.findtext("lbx:memberLike", namespaces=ns) or "").lower() in ("yes", "true")
                rewatch = (it.findtext("lbx:rewatch", namespaces=ns) or "").lower() in ("yes", "true")
                tms = it.findtext("tmdb:movieId", namespaces=ns) or ""
                tmdb_id = int(tms) if tms.isdigit() else None
                key = (norm_title(t), yr)
                if key not in ratings_map:
                    ratings_map[key] = {
                        "title": t, "year": yr, "rating": rating,
                        "liked": liked, "rewatch": rewatch, "tmdbId": tmdb_id,
                    }
                    rss_added += 1
                else:
                    cur = ratings_map[key]
                    if rating is not None:
                        cur["rating"] = rating
                    cur["liked"] = cur["liked"] or liked
                    cur["rewatch"] = cur["rewatch"] or rewatch
                    if tmdb_id:
                        cur["tmdbId"] = tmdb_id
        except Exception as e:
            print(f"[warn] RSS merge skipped: {e}")

    watched = list(prof.get("watched", []))
    for r in ratings_map.values():
        watched.append({"title": r["title"], "year": r["year"]})

    watchlist = list(prof.get("watchlist", []))
    print(
        f"[profile] user={prof.get('user')} ratings={len(ratings_map)} "
        f"(+{rss_added} live RSS) watched={len(watched)} watchlist={len(watchlist)}"
    )
    return {
        "user": prof.get("user", "reza_mohammadi"),
        "ratings": list(ratings_map.values()),
        "watched": watched,
        "watchlist": watchlist,
    }


def load_following_data(following_path: str | None) -> dict[str, Any] | None:
    """
    Load Letterboxd following ratings export (supports both compact v4 deduplicated format
    and v3 expanded per-user format). Returns normalized per-user rating lists.
    """
    if not following_path or not os.path.exists(following_path):
        return None
    with open(following_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    users_out: list[dict[str, Any]] = []
    total_rated = 0
    if raw.get("compact") and isinstance(raw.get("films"), list):
        films_table = raw["films"]
        for u in raw.get("users", []):
            uname = str(u.get("u") or "").strip()
            if not uname:
                continue
            entries: list[tuple[str, int, float, bool]] = []
            for it in u.get("f", []):
                if not it or len(it) < 2:
                    continue
                fid, r2 = int(it[0]), int(it[1])
                if r2 <= 0 or fid < 0 or fid >= len(films_table):
                    continue
                ft = films_table[fid]
                title = str(ft[0] or "").strip()
                yr = int(ft[1]) if len(ft) > 1 and ft[1] else 0
                liked = bool(len(it) > 2 and it[2])
                if title:
                    entries.append((title, yr, r2 / 2.0, liked))
            if entries:
                total_rated += len(entries)
                users_out.append({
                    "username": uname,
                    "watchedTotal": int(u.get("w") or 0),
                    "truncated": bool(u.get("tr")),
                    "ratings": entries,
                })
    else:
        for u in raw.get("users", []):
            uname = str(u.get("username") or "").strip()
            if not uname:
                continue
            entries = []
            for x in u.get("films", []):
                r = x.get("r")
                if not isinstance(r, (int, float)) or r <= 0:
                    continue
                title = str(x.get("t") or "").strip()
                yr = int(x["y"]) if x.get("y") else 0
                liked = bool(x.get("l"))
                if title:
                    entries.append((title, yr, float(r), liked))
            if entries:
                total_rated += len(entries)
                users_out.append({
                    "username": uname,
                    "watchedTotal": int(u.get("watchedTotal") or 0),
                    "truncated": bool(u.get("truncated")),
                    "ratings": entries,
                })

    print(
        f"[following] Loaded {len(users_out)} rated accounts "
        f"(completed {raw.get('completedUsers', len(users_out))}/{raw.get('followingCount', len(users_out))}) "
        f"| {total_rated:,} ratings"
    )
    return {
        "sourceUser": str(raw.get("sourceUser") or ""),
        "followingCount": int(raw.get("followingCount") or len(users_out)),
        "completedUsers": int(raw.get("completedUsers") or len(users_out)),
        "totalRated": total_rated,
        "users": users_out,
    }


def build_or_load_universe(
    data_dir: str,
    cache_dir: str,
    profile: dict[str, Any],
    following_data: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, set[str]]]:
    """
    Build unified 1920–2026 movie universe joining IMDb official TSVs, tmdb_imdb.csv,
    tmdb_2026 parquets, and MovieLens 32M/25M links. Cached to parquet for fast re-runs.
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_tag = "v6" if following_data else "v5"
    univ_cache = os.path.join(cache_dir, f"universe_{cache_tag}.parquet")
    aka_cache = os.path.join(cache_dir, f"aka_lookup_{cache_tag}.json")

    if os.path.exists(univ_cache) and os.path.exists(aka_cache):
        print(f"[cache] Loading unified universe from {univ_cache}")
        df = pd.read_parquet(univ_cache)
        with open(aka_cache, "r", encoding="utf-8") as f:
            aka_map = {k: set(v) for k, v in json.load(f).items()}
        return df, aka_map

    t0 = time.time()
    print("[data] Step 1/6: Loading IMDb title.ratings.tsv.gz...")
    ratings_df = pd.read_csv(
        os.path.join(data_dir, "title.ratings.tsv.gz"),
        sep="\t",
        dtype={"tconst": str, "averageRating": np.float32, "numVotes": np.int32},
    )
    # Keep titles with >= 400 votes OR needed for user profile / following circle matching
    user_norm_titles = set()
    for bucket in (profile["ratings"], profile["watched"], profile["watchlist"]):
        for item in bucket:
            nt = norm_title(item.get("title", ""))
            if nt:
                user_norm_titles.add(nt)
                user_norm_titles.add(norm_title_no_art(item.get("title", "")))

    following_norm_titles = set()
    if following_data:
        for u in following_data["users"]:
            for title, _yr, _r, _l in u["ratings"]:
                nt = norm_title(title)
                if nt:
                    following_norm_titles.add(nt)
                    following_norm_titles.add(norm_title_no_art(title))
    aka_watch_titles = user_norm_titles | following_norm_titles

    ratings_map_r = dict(zip(ratings_df["tconst"], ratings_df["averageRating"]))
    ratings_map_v = dict(zip(ratings_df["tconst"], ratings_df["numVotes"]))
    del ratings_df

    print("[data] Step 2/6: Streaming IMDb title.basics.tsv.gz...")
    rows = []
    with gzip.open(os.path.join(data_dir, "title.basics.tsv.gz"), "rt", encoding="utf-8") as f:
        header = f.readline()
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            tconst, ttype, ptitle, otitle, is_adult, syr, _, rmin, genres = parts[:9]
            if is_adult == "1":
                continue
            if ttype not in ("movie", "tvMovie", "tvMiniSeries"):
                continue
            if not syr.isdigit():
                continue
            yr = int(syr)
            if yr < 1915 or yr > 2026:
                continue
            nv = ratings_map_v.get(tconst, 0)
            ir = ratings_map_r.get(tconst, 0.0)
            nt_p = norm_title(ptitle)
            nt_o = norm_title(otitle)
            na_p = norm_title_no_art(ptitle)
            is_user_title = (
                nt_p in user_norm_titles
                or nt_o in user_norm_titles
                or na_p in user_norm_titles
            )
            is_fol_title = (
                bool(following_norm_titles)
                and (nt_p in following_norm_titles or nt_o in following_norm_titles or na_p in following_norm_titles)
            )
            # Keep all movies with >= 400 votes, plus any film matching user's titles or followed circle (>=50 votes)
            if ttype == "movie":
                if nv < 400 and not is_user_title and not (is_fol_title and nv >= 50):
                    continue
            else:
                # Keep tvMovie / tvMiniSeries ONLY if in user's watched/rated list (for matching/exclusion)
                if not is_user_title:
                    continue
            rt = int(rmin) if rmin.isdigit() else 0
            if ttype == "movie" and not is_user_title and (rt > 0 and (rt < 55 or rt > 400)):
                continue
            rows.append((tconst, ttype, ptitle, otitle, yr, rt, genres if genres != "\\N" else "", float(ir), int(nv)))

    df = pd.DataFrame(
        rows,
        columns=["tconst", "titleType", "title", "originalTitle", "year", "runtime", "genres", "imdbRating", "numVotes"],
    )
    print(f"  -> IMDb filtered universe: {len(df):,} titles ({time.time()-t0:.1f}s)")
    tconst_set = set(df["tconst"])

    print("[data] Step 3/6: Loading IMDb title.crew + name.basics...")
    dir_nconsts: dict[str, list[str]] = {}
    wri_nconsts: dict[str, list[str]] = {}
    needed_nconsts: set[str] = set()
    with gzip.open(os.path.join(data_dir, "title.crew.tsv.gz"), "rt", encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            tc, ds, ws = parts[0], parts[1], parts[2]
            if tc not in tconst_set:
                continue
            if ds and ds != "\\N":
                dl = ds.split(",")[:3]
                dir_nconsts[tc] = dl
                needed_nconsts.update(dl)
            if ws and ws != "\\N":
                wl = ws.split(",")[:3]
                wri_nconsts[tc] = wl
                needed_nconsts.update(wl)

    nconst_name: dict[str, str] = {}
    with gzip.open(os.path.join(data_dir, "name.basics.tsv.gz"), "rt", encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[0] in needed_nconsts:
                nconst_name[parts[0]] = parts[1]

    df["imdb_directors"] = [
        ", ".join(nconst_name[n] for n in dir_nconsts.get(tc, []) if n in nconst_name)
        for tc in df["tconst"]
    ]
    df["imdb_writers"] = [
        ", ".join(nconst_name[n] for n in wri_nconsts.get(tc, []) if n in nconst_name)
        for tc in df["tconst"]
    ]
    del dir_nconsts, wri_nconsts, needed_nconsts, nconst_name

    print("[data] Step 4/6: Streaming IMDb title.akas for international reach & alternate titles...")
    aka_regions: dict[str, set[str]] = collections.defaultdict(set)
    aka_titles_for_user: dict[str, set[str]] = collections.defaultdict(set)
    with gzip.open(os.path.join(data_dir, "title.akas.tsv.gz"), "rt", encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            tc = parts[0]
            if tc not in tconst_set:
                continue
            aka_t = parts[2]
            reg = parts[3]
            if reg and reg != "\\N":
                aka_regions[tc].add(reg)
            nt = norm_title(aka_t)
            if nt in aka_watch_titles:
                aka_titles_for_user[tc].add(nt)

    df["aka_region_count"] = [len(aka_regions.get(tc, ())) for tc in df["tconst"]]
    df["aka_has_intl"] = [bool(aka_regions.get(tc, set()) & MAJOR_INTL_REGIONS) for tc in df["tconst"]]
    df["aka_indian_only"] = [
        ("IN" in aka_regions.get(tc, set())) and not bool(aka_regions.get(tc, set()) & (MAJOR_INTL_REGIONS - {"US", "GB"}))
        and len(aka_regions.get(tc, set()) & MAJOR_INTL_REGIONS) <= 1
        for tc in df["tconst"]
    ]
    del aka_regions

    print("[data] Step 5/6: Joining TMDB+IMDb CSV (434k) and TMDB-2026 parquets...")
    tmdb1 = pd.read_csv(
        os.path.join(data_dir, "tmdb_imdb.csv"),
        usecols=[
            "id", "tconst", "title", "original_title", "original_language", "overview", "tagline",
            "production_companies", "production_countries", "keywords", "directors", "writers",
            "cast", "vote_average", "vote_count", "popularity", "budget", "revenue",
        ],
        low_memory=False,
    )
    tmdb1 = tmdb1[tmdb1["tconst"].isin(tconst_set)].drop_duplicates(subset=["tconst"], keep="first")
    tmdb1 = tmdb1.rename(columns={
        "id": "tmdbId",
        "title": "tmdb_title",
        "original_title": "tmdb_original_title",
        "vote_average": "tmdb_rating",
        "vote_count": "tmdb_votes",
        "directors": "tmdb_directors",
        "writers": "tmdb_writers",
        "cast": "tmdb_cast",
    })
    df = df.merge(tmdb1, on="tconst", how="left")
    del tmdb1

    # Join tmdb_2026 parquets for 2023–2026 rich overviews, taglines, crew (incl. cinematographers), collection_id
    t26_movies = pd.concat(
        [pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(data_dir, "tmdb_2026/data/movies/*.parquet")))],
        ignore_index=True,
    )
    t26_movies = t26_movies[t26_movies["imdb_id"].isin(tconst_set)].drop_duplicates(subset=["imdb_id"], keep="first")
    t26_mids = set(t26_movies["id"])

    t26_credits = pd.concat(
        [pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(data_dir, "tmdb_2026/data/credits/*.parquet")))],
        ignore_index=True,
    )
    t26_credits = t26_credits[t26_credits["movie_id"].isin(t26_mids)]
    t26_people = pd.concat(
        [pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(data_dir, "tmdb_2026/data/people/*.parquet")))],
        ignore_index=True,
    )
    pid_name = dict(zip(t26_people["id"], t26_people["name"]))

    t26_dirs: dict[int, list[str]] = collections.defaultdict(list)
    t26_wris: dict[int, list[str]] = collections.defaultdict(list)
    t26_dops: dict[int, list[str]] = collections.defaultdict(list)
    t26_cast: dict[int, list[tuple[int, str]]] = collections.defaultdict(list)

    for row in t26_credits.itertuples(index=False):
        nm = pid_name.get(row.person_id)
        if not nm:
            continue
        if row.type == "cast":
            order = int(row.order) if pd.notna(row.order) else 99
            if order < 6:
                t26_cast[row.movie_id].append((order, nm))
        else:
            job = str(row.job or "")
            if job == "Director" and len(t26_dirs[row.movie_id]) < 3:
                t26_dirs[row.movie_id].append(nm)
            elif job in ("Screenplay", "Writer", "Story") and len(t26_wris[row.movie_id]) < 3:
                if nm not in t26_wris[row.movie_id]:
                    t26_wris[row.movie_id].append(nm)
            elif job == "Director of Photography" and len(t26_dops[row.movie_id]) < 2:
                t26_dops[row.movie_id].append(nm)

    t26_movies["t26_directors"] = [", ".join(t26_dirs.get(m, [])) for m in t26_movies["id"]]
    t26_movies["t26_writers"] = [", ".join(t26_wris.get(m, [])) for m in t26_movies["id"]]
    t26_movies["cinematographers"] = [", ".join(t26_dops.get(m, [])) for m in t26_movies["id"]]
    t26_movies["t26_cast"] = [
        ", ".join(nm for _, nm in sorted(t26_cast.get(m, []))[:6]) for m in t26_movies["id"]
    ]
    t26_sub = t26_movies[[
        "imdb_id", "id", "original_language", "overview", "tagline", "vote_average",
        "vote_count", "popularity", "budget", "revenue", "collection_id",
        "t26_directors", "t26_writers", "cinematographers", "t26_cast",
    ]].rename(columns={
        "imdb_id": "tconst", "id": "t26_id", "original_language": "t26_lang",
        "overview": "t26_overview", "tagline": "t26_tagline",
        "vote_average": "t26_rating", "vote_count": "t26_votes",
        "popularity": "t26_pop", "budget": "t26_budget", "revenue": "t26_revenue",
    })
    df = df.merge(t26_sub, on="tconst", how="left")

    # Coalesce TMDB fields (prefer tmdb_2026 where tmdb1 is missing, and always keep fresh votes/cinematographers)
    df["tmdbId"] = df["tmdbId"].fillna(df["t26_id"])
    df["original_language"] = df["original_language"].fillna(df["t26_lang"]).fillna("")
    df["overview"] = df["overview"].fillna(df["t26_overview"]).fillna("")
    df["tagline"] = df["tagline"].fillna(df["t26_tagline"]).fillna("")
    df["tmdb_rating"] = np.where(df["t26_votes"].fillna(0) > df["tmdb_votes"].fillna(0), df["t26_rating"], df["tmdb_rating"]).astype(np.float32)
    df["tmdb_votes"] = np.maximum(df["tmdb_votes"].fillna(0), df["t26_votes"].fillna(0)).astype(np.int32)
    df["popularity"] = np.maximum(df["popularity"].fillna(0), df["t26_pop"].fillna(0)).astype(np.float32)
    df["budget"] = np.maximum(df["budget"].fillna(0), df["t26_budget"].fillna(0)).astype(np.float64)
    df["revenue"] = np.maximum(df["revenue"].fillna(0), df["t26_revenue"].fillna(0)).astype(np.float64)
    df["directors"] = df["imdb_directors"].where(df["imdb_directors"].str.len() > 0, df["tmdb_directors"].fillna(df["t26_directors"]).fillna(""))
    df["writers"] = df["imdb_writers"].where(df["imdb_writers"].str.len() > 0, df["tmdb_writers"].fillna(df["t26_writers"]).fillna(""))
    df["cast"] = df["tmdb_cast"].fillna(df["t26_cast"]).fillna("")
    df["cinematographers"] = df["cinematographers"].fillna("")
    df["keywords"] = df["keywords"].fillna("")
    df["production_companies"] = df["production_companies"].fillna("")
    df["production_countries"] = df["production_countries"].fillna("")
    df["collection_id"] = df["collection_id"].fillna(0).astype(np.int64)
    df = df.drop(
        columns=[c for c in df.columns if c.startswith("t26_") or c in ("imdb_directors", "imdb_writers", "tmdb_directors", "tmdb_writers", "tmdb_cast")],
    )

    print("[data] Step 6/6: Joining MovieLens 32M & 25M links...")
    ml32_links = pd.read_csv(os.path.join(data_dir, "ml-32m/links.csv"), dtype={"imdbId": str})
    ml32_links["tconst"] = "tt" + ml32_links["imdbId"].str.zfill(7)
    ml32_links = ml32_links.drop_duplicates(subset=["tconst"], keep="first")
    df = df.merge(ml32_links[["tconst", "movieId", "tmdbId"]].rename(columns={"movieId": "ml32Id", "tmdbId": "ml_tmdbId"}), on="tconst", how="left")
    df["tmdbId"] = df["tmdbId"].fillna(df["ml_tmdbId"]).fillna(0).astype(np.int64)
    df["ml32Id"] = df["ml32Id"].fillna(0).astype(np.int32)
    df = df.drop(columns=["ml_tmdbId"])

    ml25_links = pd.read_csv(os.path.join(data_dir, "ml-25m/links.csv"), dtype={"imdbId": str})
    ml25_links["tconst"] = "tt" + ml25_links["imdbId"].str.zfill(7)
    ml25_links = ml25_links.drop_duplicates(subset=["tconst"], keep="first")
    df = df.merge(ml25_links[["tconst", "movieId"]].rename(columns={"movieId": "ml25Id"}), on="tconst", how="left")
    df["ml25Id"] = df["ml25Id"].fillna(0).astype(np.int32)

    # Clean string cols
    for col in ("title", "originalTitle", "tmdb_title", "tmdb_original_title", "genres"):
        df[col] = df[col].fillna("").astype(str)

    df.to_parquet(univ_cache, index=False)
    with open(aka_cache, "w", encoding="utf-8") as f:
        json.dump({k: sorted(v) for k, v in aka_titles_for_user.items()}, f)
    print(f"[data] Cached unified universe ({len(df):,} rows) in {time.time()-t0:.1f}s")
    return df, aka_titles_for_user


# ==============================================================================
# 3. User Profile Matching & Ironclad Exclusion Set
# ==============================================================================

def match_profile_to_universe(
    df: pd.DataFrame, aka_map: dict[str, set[str]], profile: dict[str, Any]
) -> tuple[dict[str, dict[str, Any]], set[str], set[int], set[str], set[tuple[str, str]]]:
    """
    Match user ratings/watched/watchlist to IMDb tconsts using multi-pass exact + spelling +
    diacritic + article + IMDb AKAs + TMDB ID matching.
    Returns:
      matched_ratings: tconst -> {rating, liked, rewatch, title, year}
      excl_tconsts, excl_tmdb_ids, excl_norm_titles, excl_dir_titles
    """
    by_tmdb: dict[int, tuple[str, int]] = {}
    by_ty: dict[tuple[str, int], tuple[str, int]] = {}
    by_ty_noart: dict[tuple[str, int], tuple[str, int]] = {}
    by_title_only: dict[str, tuple[str, int]] = {}

    def register(d: dict, key: Any, tc: str, score: int):
        prev = d.get(key)
        if prev is None or score > prev[1]:
            d[key] = (tc, score)

    for row in df[["tconst", "titleType", "title", "originalTitle", "tmdb_title", "tmdb_original_title", "year", "numVotes", "tmdbId"]].itertuples(index=False):
        # Prefer movie over tvMovie/tvMiniSeries unless votes much higher
        type_bonus = 100_000_000 if row.titleType == "movie" else 0
        sc = type_bonus + int(row.numVotes)
        yr = int(row.year)
        if row.tmdbId and int(row.tmdbId) > 0:
            register(by_tmdb, int(row.tmdbId), row.tconst, sc)
        seen_names = set()
        for nm in (row.title, row.originalTitle, row.tmdb_title, row.tmdb_original_title):
            nt = norm_title(nm)
            if nt and nt not in seen_names:
                seen_names.add(nt)
                register(by_ty, (nt, yr), row.tconst, sc)
                register(by_title_only, nt, row.tconst, sc)
                na = norm_title_no_art(nm)
                if na:
                    register(by_ty_noart, (na, yr), row.tconst, sc)
        for aka_nt in aka_map.get(row.tconst, ()):
            register(by_ty, (aka_nt, yr), row.tconst, sc - 10)
            register(by_title_only, aka_nt, row.tconst, sc - 10)

    def resolve(title: str, yr: int, tmdb_id: int | None = None) -> str | None:
        if tmdb_id and tmdb_id in by_tmdb:
            return by_tmdb[tmdb_id][0]
        nt = norm_title(title)
        na = norm_title_no_art(title)
        if not nt:
            return None
        if yr > 1880:
            for dy in (0, -1, 1, -2, 2):
                hit = by_ty.get((nt, yr + dy))
                if hit:
                    return hit[0]
            for dy in (0, -1, 1):
                hit = by_ty_noart.get((na, yr + dy))
                if hit:
                    return hit[0]
        # Fallback title-only match for distinctive titles (>= 2 words or >= 8 chars)
        if len(nt) >= 8 or " " in nt:
            hit = by_title_only.get(nt)
            if hit:
                return hit[0]
        return None

    matched_ratings: dict[str, dict[str, Any]] = {}
    for r in profile["ratings"]:
        tc = resolve(r["title"], r.get("year") or 0, r.get("tmdbId"))
        if not tc:
            continue
        if r.get("rating") is None and not r.get("liked"):
            continue
        eff_rating = r["rating"] if r.get("rating") is not None else 4.25
        prev = matched_ratings.get(tc)
        if prev is None or eff_rating > prev["rating"]:
            matched_ratings[tc] = {
                "rating": float(eff_rating),
                "liked": bool(r.get("liked")),
                "rewatch": bool(r.get("rewatch")),
                "title": r["title"],
                "year": r.get("year") or 0,
            }

    excl_tconsts: set[str] = set(matched_ratings.keys())
    excl_tmdb_ids: set[int] = set()
    excl_norm_titles: set[str] = set()
    excl_dir_titles: set[tuple[str, str]] = set()

    # Collect all watched + rated + watchlist titles into exclusions
    for item in profile["watched"] + profile["watchlist"] + profile["ratings"]:
        t = item.get("title", "")
        yr = int(item.get("year") or 0)
        nt = norm_title(t)
        na = norm_title_no_art(t)
        if nt:
            excl_norm_titles.add(nt)
            if yr > 1880:
                excl_norm_titles.add(f"{nt}:{yr}")
        if na and len(na) >= 6:
            excl_norm_titles.add(f"na:{na}:{yr}" if yr > 1880 else f"na:{na}")
        tc = resolve(t, yr, item.get("tmdbId"))
        if tc:
            excl_tconsts.add(tc)

    # Enrich exclusions from matched universe rows (catches Mulholland Dr. 1999 pilot + alt titles!)
    matched_rows = df[df["tconst"].isin(excl_tconsts)]
    for row in matched_rows[["tconst", "tmdbId", "title", "originalTitle", "directors", "year"]].itertuples(index=False):
        if row.tmdbId and int(row.tmdbId) > 0:
            excl_tmdb_ids.add(int(row.tmdbId))
        first_dir = norm_title(str(row.directors or "").split(",")[0])
        for nm in (row.title, row.originalTitle):
            nt = norm_title(nm)
            na = norm_title_no_art(nm)
            if nt:
                excl_norm_titles.add(nt)
            if first_dir and na:
                excl_dir_titles.add((first_dir, na))

    # Also track collections where user loved an entry (>=4.0★) so sequels in loved franchises can be allowed
    print(
        f"[match] Matched {len(matched_ratings)}/{len(profile['ratings'])} user ratings to IMDb "
        f"| excl_tconsts={len(excl_tconsts)} excl_dir_titles={len(excl_dir_titles)}"
    )
    return matched_ratings, excl_tconsts, excl_tmdb_ids, excl_norm_titles, excl_dir_titles


# ==============================================================================
# 4. Full-Matrix Collaborative Filtering (EASE^R + SVD-64 + Calibrated Twins)
# ==============================================================================

def compute_or_load_cf(
    data_dir: str,
    cache_dir: str,
    df: pd.DataFrame,
    matched_ratings: dict[str, dict[str, Any]],
    cv_folds: dict[str, int] | None = None,
) -> dict[str, Any]:
    """
    Full-matrix CF on all 32,000,204 MovieLens ratings:
      - EASE^R rating model (closed-form, exact zero-leakage LOO because diag(B)=0!)
      - EASE^R masterpiece/love implicit model (closed-form, exact zero-leakage LOO!)
      - Truncated SVD-64 item latent factors across top 28,000 ML movies
      - Z-score calibrated Taste-Twins (top 400 twins, leak-free fold-aware CV predictions!)
    """
    os.makedirs(cache_dir, exist_ok=True)
    cf_cache = os.path.join(cache_dir, "cf_matrices_v5.npz")

    user_ml_ratings: dict[int, float] = {}
    user_ml_love: dict[int, float] = {}
    tconst_to_ml32 = dict(zip(df["tconst"], df["ml32Id"]))
    ml32_to_tconst = {int(m): tc for tc, m in tconst_to_ml32.items() if m > 0}

    for tc, info in matched_ratings.items():
        mid = int(tconst_to_ml32.get(tc, 0))
        if mid > 0:
            user_ml_ratings[mid] = info["rating"]
            love_w = 0.0
            if info["rating"] >= 4.5 or info["liked"] or info["rewatch"]:
                love_w = 1.35
            elif info["rating"] >= 4.0:
                love_w = 1.0
            elif info["rating"] >= 3.5:
                love_w = 0.35
            if love_w > 0:
                user_ml_love[mid] = love_w

    print(f"[cf] User ratings matched to MovieLens 32M: {len(user_ml_ratings)} (love seeds: {len(user_ml_love)})")

    if os.path.exists(cf_cache):
        print(f"[cache] Loading EASE^R + SVD + Twins from {cf_cache}")
        data = np.load(cf_cache, allow_pickle=True)
        return {k: data[k] for k in data.files}

    t0 = time.time()
    print("[cf] Loading 32,000,204 ratings from ml-32m/ratings.csv...")
    r_df = pd.read_csv(
        os.path.join(data_dir, "ml-32m/ratings.csv"),
        usecols=["userId", "movieId", "rating"],
        dtype={"userId": np.int32, "movieId": np.int32, "rating": np.float32},
    )
    print(f"  -> Loaded {len(r_df):,} ratings in {time.time()-t0:.1f}s")

    # Per-user mean & std across all 200,948 users
    u_ids = r_df["userId"].to_numpy()
    m_ids = r_df["movieId"].to_numpy()
    r_vals = r_df["rating"].to_numpy()
    max_u = int(u_ids.max()) + 1
    u_cnt = np.bincount(u_ids, minlength=max_u).astype(np.float32)
    u_sum = np.bincount(u_ids, weights=r_vals, minlength=max_u).astype(np.float32)
    u_sq = np.bincount(u_ids, weights=r_vals * r_vals, minlength=max_u).astype(np.float32)
    u_mean = np.divide(u_sum, np.maximum(u_cnt, 1.0))
    u_var = np.maximum(np.divide(u_sq, np.maximum(u_cnt, 1.0)) - u_mean * u_mean, 0.25)
    u_std = np.sqrt(u_var).astype(np.float32)

    z_vals = np.clip((r_vals - u_mean[u_ids]) / u_std[u_ids], -3.0, 3.0).astype(np.float32)
    love_mask = (r_vals >= 4.0) & (r_vals >= u_mean[u_ids] + 0.30)

    # Movie counts & top movie vocabularies
    max_m = int(m_ids.max()) + 1
    m_cnt = np.bincount(m_ids, minlength=max_m)
    m_sum = np.bincount(m_ids, weights=r_vals, minlength=max_m)
    m_mean = np.divide(m_sum, np.maximum(m_cnt, 1))

    # --- A. Closed-form EASE^R on top M=10,000 movies + all user ML movies ---
    M_EASE = 10_000
    valid_m = np.where(m_cnt >= 30)[0]
    order_m = valid_m[np.argsort(-m_cnt[valid_m])]
    ease_mids_set = set(order_m[:M_EASE].tolist()) | set(user_ml_ratings.keys())
    ease_mids = np.array(sorted(ease_mids_set), dtype=np.int32)
    M = len(ease_mids)
    mid_to_eidx = np.full(max_m, -1, dtype=np.int32)
    mid_to_eidx[ease_mids] = np.arange(M, dtype=np.int32)

    print(f"[cf] Building EASE^R Gram matrices for M={M:,} movies...")
    eidx = mid_to_eidx[m_ids]
    keep = eidx >= 0
    Z_mat = sp.csr_matrix(
        (z_vals[keep], (u_ids[keep], eidx[keep])),
        shape=(max_u, M),
        dtype=np.float32,
    )
    G_z = (Z_mat.T @ Z_mat).toarray().astype(np.float32)
    del Z_mat

    # Compute EASE^R z-score weights (lambda = 2500 — strong regularization for dense z-scored ratings)
    t1 = time.time()
    G_z[np.diag_indices(M)] += 2500.0
    P_z = np.linalg.inv(G_z)
    del G_z
    diag_z = np.diag(P_z).copy()
    B_z = (-P_z / diag_z[None, :]).astype(np.float32)
    del P_z
    B_z[np.diag_indices(M)] = 0.0
    print(f"  -> EASE^R z-rating matrix solved in {time.time()-t1:.1f}s")

    # EASE^R implicit love matrix
    keep_l = keep & love_mask
    L_mat = sp.csr_matrix(
        (np.ones(int(keep_l.sum()), dtype=np.float32), (u_ids[keep_l], eidx[keep_l])),
        shape=(max_u, M),
        dtype=np.float32,
    )
    G_l = (L_mat.T @ L_mat).toarray().astype(np.float32)
    del L_mat
    t2 = time.time()
    G_l[np.diag_indices(M)] += 800.0
    P_l = np.linalg.inv(G_l)
    del G_l
    diag_l = np.diag(P_l).copy()
    B_l = (-P_l / diag_l[None, :]).astype(np.float32)
    del P_l
    B_l[np.diag_indices(M)] = 0.0
    print(f"  -> EASE^R love-implicit matrix solved in {time.time()-t2:.1f}s")

    # Compute Reza's exact EASE^R scores (ZERO-LEAKAGE because diag(B)=0!)
    reza_vals = np.array(list(user_ml_ratings.values()), dtype=np.float32)
    reza_mu = float(reza_vals.mean())
    reza_std = float(max(reza_vals.std(), 0.5))
    z_reza = np.zeros(M, dtype=np.float32)
    l_reza = np.zeros(M, dtype=np.float32)
    for mid, rv in user_ml_ratings.items():
        ei = mid_to_eidx[mid]
        if ei >= 0:
            z_reza[ei] = np.clip((rv - reza_mu) / reza_std, -3.0, 3.0)
            l_reza[ei] = user_ml_love.get(mid, 0.0)

    ease_z_scores = (z_reza @ B_z).astype(np.float32)
    ease_l_scores = (l_reza @ B_l).astype(np.float32)
    # Also compute item-level CF nearest loved neighbor via B_z * positive_reza!
    pos_reza = np.maximum(z_reza, 0.0)
    # Top contributing loved movie index for each EASE item (for interpretability!)
    # Contribution of item i to item j is pos_reza[i] * B_z[i, j]
    pos_indices = np.where(pos_reza > 0.6)[0]
    contrib = B_z[pos_indices, :] * pos_reza[pos_indices, None]
    best_cf_pos_idx = pos_indices[np.argmax(contrib, axis=0)]
    best_cf_mids = ease_mids[best_cf_pos_idx].astype(np.int32)
    del B_z, B_l, contrib

    # Quick zero-leakage LOO check on Reza's matched ML ratings!
    matched_eidx = np.array([mid_to_eidx[m] for m in user_ml_ratings.keys() if mid_to_eidx[m] >= 0])
    matched_y = np.array([user_ml_ratings[ease_mids[i]] for i in matched_eidx])
    r_ez = pearsonr(ease_z_scores[matched_eidx], matched_y)[0]
    rho_ez = spearmanr(ease_z_scores[matched_eidx], matched_y)[0]
    r_el = pearsonr(ease_l_scores[matched_eidx], matched_y)[0]
    print(f"  -> EASE^R LOO on {len(matched_y)} ML films: z-rating r={r_ez:.4f} (rho={rho_ez:.4f}) | love r={r_el:.4f}")

    # --- B. Truncated SVD-64 across top 28,000 ML movies ---
    t3 = time.time()
    svd_mids = np.array(sorted(set(order_m[:28_000].tolist()) | set(user_ml_ratings.keys())), dtype=np.int32)
    M_svd = len(svd_mids)
    mid_to_sidx = np.full(max_m, -1, dtype=np.int32)
    mid_to_sidx[svd_mids] = np.arange(M_svd, dtype=np.int32)
    sidx = mid_to_sidx[m_ids]
    keep_s = sidx >= 0
    Z_svd = sp.csr_matrix(
        (z_vals[keep_s], (u_ids[keep_s], sidx[keep_s])),
        shape=(max_u, M_svd),
        dtype=np.float32,
    )
    _, s_sing, Vt = svds(Z_svd, k=64)
    del Z_svd
    ord_s = np.argsort(-s_sing)
    s_sing = s_sing[ord_s].astype(np.float32)
    svd_item_emb = (Vt[ord_s].T * np.sqrt(s_sing)[None, :]).astype(np.float32)
    # L2 normalize for cosine stability
    norms = np.linalg.norm(svd_item_emb, axis=1, keepdims=True)
    svd_item_emb = svd_item_emb / np.maximum(norms, 1e-6)
    print(f"  -> SVD-64 across {M_svd:,} movies computed in {time.time()-t3:.1f}s")

    # --- C. Z-Score Calibrated Taste-Twins (Top 400 twins, min 30 shared films) ---
    t4 = time.time()
    reza_mids_arr = np.array(sorted(user_ml_ratings.keys()), dtype=np.int32)
    reza_r_lookup = np.full(max_m, np.nan, dtype=np.float32)
    for mid, rv in user_ml_ratings.items():
        reza_r_lookup[mid] = (rv - reza_mu) / reza_std

    in_reza = ~np.isnan(reza_r_lookup[m_ids])
    u_sh = u_ids[in_reza]
    x_sh = z_vals[in_reza]
    y_sh = reza_r_lookup[m_ids[in_reza]]

    n_sh = np.bincount(u_sh, minlength=max_u).astype(np.float32)
    sx = np.bincount(u_sh, weights=x_sh, minlength=max_u)
    sy = np.bincount(u_sh, weights=y_sh, minlength=max_u)
    sxx = np.bincount(u_sh, weights=x_sh * x_sh, minlength=max_u)
    syy = np.bincount(u_sh, weights=y_sh * y_sh, minlength=max_u)
    sxy = np.bincount(u_sh, weights=x_sh * y_sh, minlength=max_u)

    valid_u = n_sh >= 30
    num = n_sh * sxy - sx * sy
    den = np.sqrt(np.maximum((n_sh * sxx - sx * sx) * (n_sh * syy - sy * sy), 1e-9))
    corr = np.where(valid_u, num / den, -1.0)
    # Empirical-Bayes shrunk correlation so 30-shared flukes don't beat 180-shared true twins
    shrunk_corr = corr * (n_sh / (n_sh + 35.0))
    N_TWINS = 400
    twin_uids = np.argsort(-shrunk_corr)[:N_TWINS]
    twin_uids = twin_uids[corr[twin_uids] > 0.15]
    twin_corrs = corr[twin_uids].astype(np.float32)
    twin_weights = (np.maximum(twin_corrs, 0.0) ** 2 * np.minimum(1.0, n_sh[twin_uids] / 60.0)).astype(np.float32)
    avg_twin_corr = float(twin_corrs[:150].mean()) if len(twin_corrs) else 0.0
    print(f"  -> Found {len(twin_uids)} Taste-Twins (top-150 avg r={avg_twin_corr:.3f}, all-400 avg r={float(twin_corrs.mean()):.3f}) in {time.time()-t4:.1f}s")

    # Aggregate twin ratings for ALL movies in MovieLens 32M!
    twin_w_lookup = np.zeros(max_u, dtype=np.float32)
    twin_w_lookup[twin_uids] = twin_weights
    is_twin_row = twin_w_lookup[u_ids] > 0

    tw_m = m_ids[is_twin_row]
    tw_w = twin_w_lookup[u_ids[is_twin_row]]
    tw_z = z_vals[is_twin_row]
    tw_loved = love_mask[is_twin_row].astype(np.float32)

    twin_count = np.bincount(tw_m, minlength=max_m).astype(np.int32)
    twin_w_sum = np.bincount(tw_m, weights=tw_w, minlength=max_m).astype(np.float32)
    twin_wz_sum = np.bincount(tw_m, weights=tw_w * tw_z, minlength=max_m).astype(np.float32)
    twin_wl_sum = np.bincount(tw_m, weights=tw_w * tw_loved, minlength=max_m).astype(np.float32)

    # Empirical-Bayes shrunk z-score & love pct
    twin_z_shrunk = (twin_wz_sum / (twin_w_sum + 1.2)).astype(np.float32)
    twin_love_raw = np.where(twin_w_sum > 0, (twin_wl_sum / np.maximum(twin_w_sum, 1e-6)) * 100.0, 0.0).astype(np.float32)
    # Prior love rate ~ 40% for smoothing
    twin_love_shrunk = ((twin_wl_sum + 0.40 * 1.5) / (twin_w_sum + 1.5)).astype(np.float32)

    # Keep compact sparse ratings of top-1500 candidate twins so CV folds recompute twin weights with ZERO leakage!
    cand_twin_uids = np.argsort(-shrunk_corr)[:1500]
    cand_twin_uids = cand_twin_uids[n_sh[cand_twin_uids] >= 25]
    cand_u_map = np.full(max_u, -1, dtype=np.int32)
    cand_u_map[cand_twin_uids] = np.arange(len(cand_twin_uids), dtype=np.int32)
    is_cand_twin = cand_u_map[u_ids] >= 0
    ct_u = cand_u_map[u_ids[is_cand_twin]].astype(np.int16)
    ct_m = m_ids[is_cand_twin].astype(np.int32)
    ct_z = z_vals[is_cand_twin].astype(np.float16)
    ct_l = love_mask[is_cand_twin].astype(np.uint8)

    # Keep only movies with >=1 rating in ml32 to save compactly
    ml_all_mids = np.where(m_cnt > 0)[0].astype(np.int32)
    out = {
        "ease_mids": ease_mids,
        "ease_z_scores": ease_z_scores,
        "ease_l_scores": ease_l_scores,
        "best_cf_mids": best_cf_mids,
        "svd_mids": svd_mids,
        "svd_item_emb": svd_item_emb,
        "ml_all_mids": ml_all_mids,
        "ml_count": m_cnt[ml_all_mids].astype(np.int32),
        "ml_mean": m_mean[ml_all_mids].astype(np.float32),
        "twin_count": twin_count[ml_all_mids],
        "twin_z_shrunk": twin_z_shrunk[ml_all_mids],
        "twin_love_raw": twin_love_raw[ml_all_mids],
        "twin_love_shrunk": twin_love_shrunk[ml_all_mids],
        "ct_n_users": np.array([len(cand_twin_uids)], dtype=np.int32),
        "ct_u": ct_u,
        "ct_m": ct_m,
        "ct_z": ct_z,
        "ct_l": ct_l,
        "num_twins": np.array([len(twin_uids)], dtype=np.int32),
        "avg_twin_corr": np.array([avg_twin_corr], dtype=np.float32),
        "total_corpus": np.array([len(r_df)], dtype=np.int64),
    }
    np.savez_compressed(cf_cache, **out)
    print(f"[cf] Saved CF artifacts to {cf_cache} (total {time.time()-t0:.1f}s)")
    return out


def compute_fold_twin_features(
    cf: dict[str, Any],
    tr_ml_ids: np.ndarray,
    tr_y: np.ndarray,
    eval_ml_ids: np.ndarray,
    n_twins: int = 400,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recompute Taste-Twin correlations strictly on training fold to guarantee zero CV leakage."""
    n_u = int(cf["ct_n_users"][0])
    ct_u = cf["ct_u"].astype(np.int32)
    ct_m = cf["ct_m"].astype(np.int32)
    ct_z = cf["ct_z"].astype(np.float32)
    ct_l = cf["ct_l"].astype(np.float32)

    valid_tr = tr_ml_ids > 0
    if valid_tr.sum() < 20:
        z = np.zeros(len(eval_ml_ids), dtype=np.float32)
        return z, np.full(len(eval_ml_ids), 0.40, dtype=np.float32), z

    max_m = max(int(ct_m.max()), int(tr_ml_ids.max()), int(eval_ml_ids.max())) + 1
    mu, sd = float(tr_y[valid_tr].mean()), float(max(tr_y[valid_tr].std(), 0.5))
    tr_z_lut = np.full(max_m, np.nan, dtype=np.float32)
    tr_z_lut[tr_ml_ids[valid_tr]] = (tr_y[valid_tr] - mu) / sd

    in_tr = ~np.isnan(tr_z_lut[ct_m])
    u_sh = ct_u[in_tr]
    x_sh = ct_z[in_tr]
    y_sh = tr_z_lut[ct_m[in_tr]]

    n_sh = np.bincount(u_sh, minlength=n_u).astype(np.float32)
    sx = np.bincount(u_sh, weights=x_sh, minlength=n_u)
    sy = np.bincount(u_sh, weights=y_sh, minlength=n_u)
    sxx = np.bincount(u_sh, weights=x_sh * x_sh, minlength=n_u)
    syy = np.bincount(u_sh, weights=y_sh * y_sh, minlength=n_u)
    sxy = np.bincount(u_sh, weights=x_sh * y_sh, minlength=n_u)

    num = n_sh * sxy - sx * sy
    den = np.sqrt(np.maximum((n_sh * sxx - sx * sx) * (n_sh * syy - sy * sy), 1e-9))
    corr = np.where(n_sh >= 20, num / den, -1.0)
    shrunk = corr * (n_sh / (n_sh + 30.0))
    top_u = np.argsort(-shrunk)[:n_twins]
    top_u = top_u[corr[top_u] > 0.12]
    w_u = np.zeros(n_u, dtype=np.float32)
    w_u[top_u] = (np.maximum(corr[top_u], 0.0) ** 2 * np.minimum(1.0, n_sh[top_u] / 50.0)).astype(np.float32)

    # Aggregate only on eval movie IDs
    eval_set = np.zeros(max_m, dtype=bool)
    ev_pos = eval_ml_ids[eval_ml_ids > 0]
    eval_set[ev_pos] = True
    keep = (w_u[ct_u] > 0) & eval_set[ct_m]
    km = ct_m[keep]
    kw = w_u[ct_u[keep]]
    kz = ct_z[keep]
    kl = ct_l[keep]

    cnt = np.bincount(km, minlength=max_m).astype(np.float32)
    ws = np.bincount(km, weights=kw, minlength=max_m).astype(np.float32)
    wzs = np.bincount(km, weights=kw * kz, minlength=max_m).astype(np.float32)
    wls = np.bincount(km, weights=kw * kl, minlength=max_m).astype(np.float32)

    z_pred = wzs / (ws + 1.2)
    l_pred = (wls + 0.40 * 1.5) / (ws + 1.5)

    out_z = np.where(eval_ml_ids > 0, z_pred[np.maximum(eval_ml_ids, 0)], 0.0).astype(np.float32)
    out_l = np.where(eval_ml_ids > 0, l_pred[np.maximum(eval_ml_ids, 0)], 0.40).astype(np.float32)
    out_c = np.where(eval_ml_ids > 0, cnt[np.maximum(eval_ml_ids, 0)], 0.0).astype(np.float32)
    return out_z, out_l, out_c


# ==============================================================================
# 4B. Letterboxd Following Circle Engine (Strictly Leak-Free Fold-Aware)
# ==============================================================================

CIRCLE_FEAT_DIM = 10


def match_following_to_universe(
    df: pd.DataFrame,
    aka_map: dict[str, set[str]],
    following_data: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """
    Match all followed accounts' Letterboxd ratings & likes to IMDb tconsts using strict
    year-consistent title + spelling + article + AKA matching (never conflating remakes).
    Per-user (mean, std) are computed strictly on each friend's own ratings (zero target leakage).
    """
    if not following_data or not following_data.get("users"):
        return None
    t0 = time.time()

    by_ty: dict[tuple[str, int], tuple[str, int]] = {}
    by_ty_noart: dict[tuple[str, int], tuple[str, int]] = {}
    by_title_only: dict[str, tuple[str, int]] = {}

    def register(d: dict, key: Any, tc: str, score: int):
        prev = d.get(key)
        if prev is None or score > prev[1]:
            d[key] = (tc, score)

    for row in df[["tconst", "titleType", "title", "originalTitle", "tmdb_title", "tmdb_original_title", "year", "numVotes"]].itertuples(index=False):
        type_bonus = 100_000_000 if row.titleType == "movie" else 0
        sc = type_bonus + int(row.numVotes)
        yr = int(row.year)
        seen_names = set()
        for nm in (row.title, row.originalTitle, row.tmdb_title, row.tmdb_original_title):
            nt = norm_title(nm)
            if nt and nt not in seen_names:
                seen_names.add(nt)
                register(by_ty, (nt, yr), row.tconst, sc)
                register(by_title_only, nt, row.tconst, sc)
                na = norm_title_no_art(nm)
                if na:
                    register(by_ty_noart, (na, yr), row.tconst, sc)
        for aka_nt in aka_map.get(row.tconst, ()):
            register(by_ty, (aka_nt, yr), row.tconst, sc - 10)
            register(by_title_only, aka_nt, row.tconst, sc - 10)

    title_cache: dict[tuple[str, int], str | None] = {}

    def resolve(title: str, yr: int) -> str | None:
        ck = (title, yr)
        if ck in title_cache:
            return title_cache[ck]
        nt = norm_title(title)
        na = norm_title_no_art(title)
        hit_tc: str | None = None
        if nt:
            if yr > 1880:
                for dy in (0, -1, 1, -2, 2):
                    hit = by_ty.get((nt, yr + dy))
                    if hit:
                        hit_tc = hit[0]
                        break
                if hit_tc is None and na:
                    for dy in (0, -1, 1):
                        hit = by_ty_noart.get((na, yr + dy))
                        if hit:
                            hit_tc = hit[0]
                            break
            elif len(nt) >= 8 or " " in nt:
                hit = by_title_only.get(nt)
                if hit:
                    hit_tc = hit[0]
        title_cache[ck] = hit_tc
        return hit_tc

    tc_to_cid: dict[str, int] = {}
    usernames: list[str] = []
    u_means: list[float] = []
    u_stds: list[float] = []
    u_idx_list: list[int] = []
    m_idx_list: list[int] = []
    r_list: list[float] = []
    z_list: list[float] = []
    love_list: list[float] = []
    hate_list: list[float] = []
    like_list: list[float] = []

    raw_total = 0
    matched_total = 0

    for u in following_data["users"]:
        raw_total += len(u["ratings"])
        per_tc: dict[str, tuple[float, bool]] = {}
        for title, yr, rating, liked in u["ratings"]:
            tc = resolve(title, yr)
            if not tc:
                continue
            prev = per_tc.get(tc)
            if prev is None or rating > prev[0]:
                per_tc[tc] = (float(rating), bool(liked))
        if len(per_tc) < 15:
            continue
        vals = np.array([v[0] for v in per_tc.values()], dtype=np.float32)
        mu = float(vals.mean())
        sd = float(max(vals.std(), 0.50))
        uid = len(usernames)
        usernames.append(u["username"])
        u_means.append(mu)
        u_stds.append(sd)
        for tc, (rv, lk) in per_tc.items():
            cid = tc_to_cid.get(tc)
            if cid is None:
                cid = len(tc_to_cid)
                tc_to_cid[tc] = cid
            zv = float(np.clip((rv - mu) / sd, -3.0, 3.0))
            lv = 1.0 if (rv >= 4.0 or (rv >= 3.5 and zv >= 0.85) or (lk and rv >= 3.5)) else 0.0
            hv = 1.0 if (rv <= 2.0 or (rv <= 2.5 and zv <= -0.85)) else 0.0
            u_idx_list.append(uid)
            m_idx_list.append(cid)
            r_list.append(rv)
            z_list.append(zv)
            love_list.append(lv)
            hate_list.append(hv)
            like_list.append(1.0 if lk else 0.0)
        matched_total += len(per_tc)

    if not usernames or not tc_to_cid:
        return None

    M = len(tc_to_cid)
    U = len(usernames)
    u_arr = np.array(u_idx_list, dtype=np.int16)
    m_arr = np.array(m_idx_list, dtype=np.int32)
    r_arr = np.array(r_list, dtype=np.float32)
    z_arr = np.array(z_list, dtype=np.float32)
    love_arr = np.array(love_list, dtype=np.float32)
    hate_arr = np.array(hate_list, dtype=np.float32)
    like_arr = np.array(like_list, dtype=np.float32)

    Z_dense = sp.csr_matrix((z_arr, (m_arr, u_arr.astype(np.int32))), shape=(M, U), dtype=np.float32)
    raw_cnt = np.bincount(m_arr, minlength=M).astype(np.int32)
    raw_sum = np.bincount(m_arr, weights=r_arr, minlength=M).astype(np.float32)
    raw_love_sum = np.bincount(m_arr, weights=love_arr, minlength=M).astype(np.float32)
    raw_mean = np.divide(raw_sum, np.maximum(raw_cnt, 1)).astype(np.float32)
    raw_love_pct = np.divide(raw_love_sum * 100.0, np.maximum(raw_cnt, 1)).astype(np.float32)

    print(
        f"[circle] Matched {matched_total:,}/{raw_total:,} following ratings ({100.0*matched_total/max(raw_total,1):.1f}%) "
        f"across {U} active raters & {M:,} unique IMDb movies in {time.time()-t0:.1f}s"
    )
    return {
        "n_users": U,
        "n_movies": M,
        "usernames": usernames,
        "following_count": int(following_data.get("followingCount") or U),
        "completed_users": int(following_data.get("completedUsers") or U),
        "total_matched_ratings": matched_total,
        "u_means": np.array(u_means, dtype=np.float32),
        "u_stds": np.array(u_stds, dtype=np.float32),
        "tc_to_cid": tc_to_cid,
        "u_idx": u_arr,
        "m_idx": m_arr,
        "r_val": r_arr,
        "z_val": z_arr,
        "love_val": love_arr,
        "hate_val": hate_arr,
        "like_val": like_arr,
        "Z_dense": Z_dense,
        "raw_count": raw_cnt,
        "raw_mean": raw_mean,
        "raw_love_pct": raw_love_pct,
    }


def _fit_circle_user_weights(
    circle: dict[str, Any],
    fit_cids: np.ndarray,
    fit_y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute shrunk user taste weights strictly on training indices (zero leakage)."""
    U = circle["n_users"]
    M = circle["n_movies"]
    fit_mu = float(fit_y.mean()) if len(fit_y) else 2.86
    fit_sd = float(max(fit_y.std(), 0.50)) if len(fit_y) else 0.90

    y_lut = np.full(M, np.nan, dtype=np.float32)
    valid = fit_cids >= 0
    if valid.sum() < 15:
        z = np.zeros(U, dtype=np.float32)
        return z, z, z, z, fit_mu
    y_lut[fit_cids[valid]] = (fit_y[valid] - fit_mu) / fit_sd

    m_arr = circle["m_idx"]
    u_arr = circle["u_idx"].astype(np.int32)
    z_arr = circle["z_val"]
    in_fit = ~np.isnan(y_lut[m_arr])

    u_sh = u_arr[in_fit]
    x_sh = z_arr[in_fit]
    y_sh = y_lut[m_arr[in_fit]]

    n_sh = np.bincount(u_sh, minlength=U).astype(np.float32)
    sx = np.bincount(u_sh, weights=x_sh, minlength=U)
    sy = np.bincount(u_sh, weights=y_sh, minlength=U)
    sxx = np.bincount(u_sh, weights=x_sh * x_sh, minlength=U)
    syy = np.bincount(u_sh, weights=y_sh * y_sh, minlength=U)
    sxy = np.bincount(u_sh, weights=x_sh * y_sh, minlength=U)

    num = n_sh * sxy - sx * sy
    den = np.sqrt(np.maximum((n_sh * sxx - sx * sx) * (n_sh * syy - sy * sy), 1e-9))
    corr = np.where(n_sh >= 12, num / den, 0.0).astype(np.float32)
    shrunk = (np.maximum(corr, 0.0) * (n_sh / (n_sh + 18.0))).astype(np.float32)
    shrunk = np.where(corr > 0.08, shrunk, 0.0).astype(np.float32)
    w2 = (shrunk ** 2).astype(np.float32)
    w4 = (shrunk ** 4).astype(np.float32)
    return w2, w4, corr, shrunk, fit_mu


def _agg_circle_univariate(
    circle: dict[str, Any],
    w2: np.ndarray,
    w4: np.ndarray,
    fit_mu: float,
    target_cids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized aggregation of 9 univariate circle features + coverage confidence."""
    M = circle["n_movies"]
    m_arr = circle["m_idx"]
    u_arr = circle["u_idx"].astype(np.int32)
    z_arr = circle["z_val"]
    r_arr = circle["r_val"]
    love_arr = circle["love_val"]
    hate_arr = circle["hate_val"]
    like_arr = circle["like_val"]

    kw2 = w2[u_arr]
    kw4 = w4[u_arr]
    pos = kw2 > 0

    km = m_arr[pos]
    pw2 = kw2[pos]
    pw4 = kw4[pos]
    pz = z_arr[pos]
    pr = r_arr[pos]
    plv = love_arr[pos]
    pht = hate_arr[pos]
    plk = like_arr[pos]

    cnt = np.bincount(km, minlength=M).astype(np.float32)
    ws2 = np.bincount(km, weights=pw2, minlength=M).astype(np.float32)
    ws4 = np.bincount(km, weights=pw4, minlength=M).astype(np.float32)
    wz2 = np.bincount(km, weights=pw2 * pz, minlength=M).astype(np.float32)
    wz2_sq = np.bincount(km, weights=pw2 * pz * pz, minlength=M).astype(np.float32)
    wz4 = np.bincount(km, weights=pw4 * pz, minlength=M).astype(np.float32)
    wr2 = np.bincount(km, weights=pw2 * pr, minlength=M).astype(np.float32)
    wl2 = np.bincount(km, weights=pw2 * plv, minlength=M).astype(np.float32)
    wh2 = np.bincount(km, weights=pw2 * pht, minlength=M).astype(np.float32)
    wlk2 = np.bincount(km, weights=pw2 * plk, minlength=M).astype(np.float32)

    z_broad = wz2 / (ws2 + 0.35)
    z_elite = wz4 / (ws4 + 0.08)
    raw_wavg = (wr2 + 0.35 * fit_mu) / (ws2 + 0.35)
    love_s = (wl2 + 0.35 * 0.30) / (ws2 + 0.35)
    hate_s = (wh2 + 0.35 * 0.25) / (ws2 + 0.35)
    like_s = (wlk2 + 0.35 * 0.15) / (ws2 + 0.35)
    mean_z = wz2 / np.maximum(ws2, 1e-6)
    var_z = np.maximum(wz2_sq / np.maximum(ws2, 1e-6) - mean_z * mean_z, 0.0)
    std_z = np.where(cnt >= 2, np.sqrt(var_z), 0.0).astype(np.float32)
    log_cnt = np.log1p(cnt).astype(np.float32)
    log_wsum = np.log1p(ws2 * 5.0).astype(np.float32)
    cov_m = (ws2 / (ws2 + 0.30)).astype(np.float32)

    N = len(target_cids)
    has_c = target_cids >= 0
    idx = np.maximum(target_cids, 0)
    out = np.zeros((N, 9), dtype=np.float32)
    out[:, 0] = np.where(has_c, z_broad[idx], 0.0)
    out[:, 1] = np.where(has_c, z_elite[idx], 0.0)
    out[:, 2] = np.where(has_c, raw_wavg[idx], fit_mu)
    out[:, 3] = np.where(has_c, love_s[idx], 0.30)
    out[:, 4] = np.where(has_c, hate_s[idx], 0.25)
    out[:, 5] = np.where(has_c, like_s[idx], 0.15)
    out[:, 6] = np.where(has_c, std_z[idx], 0.0)
    out[:, 7] = np.where(has_c, log_cnt[idx], 0.0)
    out[:, 8] = np.where(has_c, log_wsum[idx], 0.0)
    cov = np.where(has_c, cov_m[idx], 0.0).astype(np.float32)
    return out, cov


def compute_fold_circle_features(
    circle: dict[str, Any] | None,
    tr_tconsts: list[str] | np.ndarray,
    tr_y: np.ndarray,
    eval_tconsts: list[str] | np.ndarray,
    is_train_self: bool = False,
    fold_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build strictly leak-free 10-dim Letterboxd Circle feature matrix + smooth coverage [0, 1):
      0: c_z_broad (r^2-weighted shrunk z-score)
      1: c_z_elite (r^4-weighted super-twin z-score)
      2: c_raw_wavg (r^2-weighted shrunk star average)
      3: c_love, 4: c_hate, 5: c_like
      6: c_std (disagreement across friends)
      7: c_log_cnt, 8: c_log_wsum
      9: c_ridge (decorrelated multivariate Ridge across all active followed users)
    When is_train_self=True, ALL 10 features (both univariate weights AND multivariate Ridge)
    are computed strictly inner-OOF so in-fold leakage is literally zero.
    """
    N_ev = len(eval_tconsts)
    fit_mu = float(tr_y.mean()) if len(tr_y) else 2.86
    if circle is None:
        empty = np.zeros((N_ev, CIRCLE_FEAT_DIM), dtype=np.float32)
        empty[:, 2] = fit_mu
        empty[:, 3] = 0.30
        empty[:, 4] = 0.25
        empty[:, 5] = 0.15
        empty[:, 9] = fit_mu
        return empty, np.zeros(N_ev, dtype=np.float32)

    tc_to_cid = circle["tc_to_cid"]
    Z_dense = circle["Z_dense"]
    tr_cids = np.array([tc_to_cid.get(tc, -1) for tc in tr_tconsts], dtype=np.int32)
    ev_cids = np.array([tc_to_cid.get(tc, -1) for tc in eval_tconsts], dtype=np.int32)

    def get_Z(cids: np.ndarray) -> np.ndarray:
        out_Z = np.zeros((len(cids), circle["n_users"]), dtype=np.float32)
        pos = cids >= 0
        if pos.any():
            out_Z[pos] = Z_dense[cids[pos]].toarray()
        return out_Z

    Z_tr = get_Z(tr_cids)
    alphas = np.logspace(0.5, 3.5, 16)

    if is_train_self:
        C_out = np.zeros((N_ev, CIRCLE_FEAT_DIM), dtype=np.float32)
        cov_out = np.zeros(N_ev, dtype=np.float32)
        C_out[:, 2] = fit_mu
        C_out[:, 3] = 0.30
        C_out[:, 4] = 0.25
        C_out[:, 5] = 0.15
        C_out[:, 9] = fit_mu
        ibins = (tr_y >= 3.5).astype(int)
        iskf = StratifiedKFold(n_splits=5, shuffle=True, random_state=fold_seed)
        for itr, iva in iskf.split(np.arange(len(tr_y)), ibins):
            w2, w4, _, _, imu = _fit_circle_user_weights(circle, tr_cids[itr], tr_y[itr])
            uni_va, cov_va = _agg_circle_univariate(circle, w2, w4, imu, tr_cids[iva])
            C_out[iva, :9] = uni_va
            cov_out[iva] = cov_va
            v_itr = tr_cids[itr] >= 0
            v_iva = tr_cids[iva] >= 0
            if v_itr.sum() >= 30 and v_iva.any():
                rm = RidgeCV(alphas=alphas).fit(Z_tr[itr][v_itr], tr_y[itr][v_itr])
                p_va = rm.predict(Z_tr[iva][v_iva]).astype(np.float32)
                C_out[iva[v_iva], 9] = p_va
        return C_out, cov_out

    w2, w4, _, _, mu = _fit_circle_user_weights(circle, tr_cids, tr_y)
    uni_ev, cov_ev = _agg_circle_univariate(circle, w2, w4, mu, ev_cids)
    ridge_ev = np.full(N_ev, mu, dtype=np.float32)
    v_tr = tr_cids >= 0
    v_ev = ev_cids >= 0
    if v_tr.sum() >= 30 and v_ev.any():
        rm = RidgeCV(alphas=alphas).fit(Z_tr[v_tr], tr_y[v_tr])
        Z_ev_pos = Z_dense[ev_cids[v_ev]].toarray()
        ridge_ev[v_ev] = rm.predict(Z_ev_pos).astype(np.float32)

    return np.column_stack([uni_ev, ridge_ev]).astype(np.float32), cov_ev


def compute_full_circle_display(
    circle: dict[str, Any] | None,
    tr_tconsts: list[str] | np.ndarray,
    tr_y: np.ndarray,
    all_tconsts: list[str] | np.ndarray,
) -> dict[str, Any]:
    """Compute transparent display stats & full-data summary for output JSONs & TV badges."""
    N = len(all_tconsts)
    if circle is None:
        return {
            "count": np.zeros(N, dtype=np.int32),
            "avg": np.zeros(N, dtype=np.float32),
            "love_pct": np.zeros(N, dtype=np.float32),
            "z_broad": np.zeros(N, dtype=np.float32),
            "cov": np.zeros(N, dtype=np.float32),
            "active_raters": 0,
            "following_count": 0,
            "total_matched_ratings": 0,
            "matched_movies": 0,
            "avg_top10_corr": 0.0,
            "top_twins": [],
        }

    tc_to_cid = circle["tc_to_cid"]
    tr_cids = np.array([tc_to_cid.get(tc, -1) for tc in tr_tconsts], dtype=np.int32)
    all_cids = np.array([tc_to_cid.get(tc, -1) for tc in all_tconsts], dtype=np.int32)

    w2, w4, corr, shrunk, mu = _fit_circle_user_weights(circle, tr_cids, tr_y)
    uni_all, cov_all = _agg_circle_univariate(circle, w2, w4, mu, all_cids)

    has_c = all_cids >= 0
    idx = np.maximum(all_cids, 0)
    raw_cnt = np.where(has_c, circle["raw_count"][idx], 0).astype(np.int32)
    raw_avg = np.where(has_c, circle["raw_mean"][idx], 0.0).astype(np.float32)
    raw_love = np.where(has_c, circle["raw_love_pct"][idx], 0.0).astype(np.float32)

    order = np.argsort(-corr)
    top_twins = [
        {"user": circle["usernames"][int(u)], "corr": round(float(corr[u]), 3)}
        for u in order[:10]
        if corr[u] > 0.15
    ]
    top10_corrs = [float(corr[u]) for u in order[:10] if corr[u] > 0.15]
    avg_top10 = float(np.mean(top10_corrs)) if top10_corrs else 0.0

    return {
        "count": raw_cnt,
        "avg": raw_avg,
        "love_pct": raw_love,
        "z_broad": uni_all[:, 0].astype(np.float32),
        "cov": cov_all.astype(np.float32),
        "active_raters": int(circle["n_users"]),
        "following_count": int(circle["following_count"]),
        "total_matched_ratings": int(circle["total_matched_ratings"]),
        "matched_movies": int(circle["n_movies"]),
        "avg_top10_corr": round(avg_top10, 3),
        "top_twins": top_twins,
    }


# ==============================================================================
# 5. Cleaned Tag Genome & Pretrained BGE Neural Embeddings
# ==============================================================================

def load_clean_genome(data_dir: str, cache_dir: str, df: pd.DataFrame) -> tuple[dict[int, int], np.ndarray, list[str]]:
    """Load MovieLens 25M Tag Genome restricted strictly to clean cinematic tags."""
    cache_file = os.path.join(cache_dir, "clean_genome_v5.npz")
    if os.path.exists(cache_file):
        d = np.load(cache_file, allow_pickle=True)
        mids = d["mids"].tolist()
        return {m: i for i, m in enumerate(mids)}, d["mat"], d["tags"].tolist()

    t0 = time.time()
    tags_df = pd.read_csv(os.path.join(data_dir, "ml-25m/genome-tags.csv"))
    clean_mask = tags_df["tag"].apply(is_clean_tag)
    clean_tags_df = tags_df[clean_mask].reset_index(drop=True)
    tid_to_col = {int(r.tagId): i for i, r in enumerate(clean_tags_df.itertuples(index=False))}
    tag_names = clean_tags_df["tag"].tolist()
    print(f"[genome] Filtered Tag Genome: {len(tag_names)}/{len(tags_df)} clean cinematic tags (stripped {len(tags_df)-len(tag_names)} junk/meta tags)")

    needed_ml25 = set(int(x) for x in df["ml25Id"].unique() if x > 0)
    gs = pd.read_csv(
        os.path.join(data_dir, "ml-25m/genome-scores.csv"),
        dtype={"movieId": np.int32, "tagId": np.int32, "relevance": np.float32},
    )
    gs = gs[gs["movieId"].isin(needed_ml25) & gs["tagId"].isin(tid_to_col)]
    mids = sorted(gs["movieId"].unique().tolist())
    mid_to_row = {m: i for i, m in enumerate(mids)}
    mat = np.zeros((len(mids), len(tag_names)), dtype=np.float32)
    rows = gs["movieId"].map(mid_to_row).to_numpy()
    cols = gs["tagId"].map(tid_to_col).to_numpy()
    mat[rows, cols] = gs["relevance"].to_numpy()
    np.savez_compressed(cache_file, mids=np.array(mids, dtype=np.int32), mat=mat, tags=np.array(tag_names, dtype=object))
    print(f"[genome] Built clean genome matrix {mat.shape} in {time.time()-t0:.1f}s")
    return mid_to_row, mat, tag_names


def is_clean_candidate(row: Any, fav_directors: set[str], loved_collections: set[int]) -> bool:
    """High-precision hygiene filter for candidate recommendations (applied to candidates only, NOT training)."""
    if row.titleType != "movie":
        return False
    yr = int(row.year)
    if yr < 1920 or yr > 2026:
        return False
    rt = int(row.runtime)
    if rt < 60 or rt > 340:
        return False
    genres = set(g.strip() for g in str(row.genres).split(",") if g.strip())
    if not genres or (genres & BAD_GENRES):
        return False
    if float(row.imdbRating) < 6.5:
        return False

    # Origin & language hygiene (exclude Indian regional cinema per v4 spec)
    lang = str(row.original_language or "").strip().lower()
    if lang in INDIAN_LANGS:
        return False
    countries = [c.strip() for c in str(row.production_countries or "").split(",") if c.strip()]
    if countries and all(c.lower() == "india" for c in countries):
        return False
    if not countries and not lang and bool(row.aka_indian_only):
        return False

    # Exclude TV-movie / Hallmark / Lifetime / faith-melodrama / concert / stand-up fluff
    comps = str(row.production_companies or "").lower()
    for bad in JUNK_STUDIOS:
        if bad in comps:
            return False
    if JUNK_TITLE_PATTERNS.search(str(row.title or "")):
        return False
    kw_low = str(row.keywords or "").lower()
    ov_low = str(row.overview or "").lower()
    if any(k in kw_low for k in ("stand-up comedy", "comedy special", "concert film", "hallmark", "christmas")):
        if "christmas" not in str(row.title or "").lower() or "hallmark" in comps or "hallmark" in kw_low or "christmas" in kw_low:
            if "stand-up" in kw_low or "concert film" in kw_low or "hallmark" in kw_low or ("christmas" in kw_low and yr >= 2015 and float(row.numVotes) < 40000):
                return False
    if "stand-up special" in ov_low or "comedy special" in ov_low:
        return False

    # Anti-franchise mid-sequel filter unless user loved an entry in the collection
    col_id = int(row.collection_id or 0)
    if SEQUEL_PATTERN.search(str(row.title or "")):
        if col_id == 0 or col_id not in loved_collections:
            # Allow classic standalone exceptions like "Three Colors:" or "Before ..."
            if not re.match(r"(?i)^(three colou?rs|before |the godfather|the decalogue|dekalog)", str(row.title or "")):
                return False

    # Era-appropriate vote & international distribution floor (anti-stub 2020s!)
    nv = int(row.numVotes)
    tv = int(row.tmdb_votes or 0)
    aka_n = int(row.aka_region_count or 0)
    c_cnt = int(getattr(row, "circle_count", 0) or 0)
    dirs = [d.strip() for d in str(row.directors or "").split(",") if d.strip()]
    is_fav_dir = any(d in fav_directors for d in dirs)
    is_circle_backed = c_cnt >= 4

    if yr < 1960:
        if nv < 800 and not is_fav_dir and not is_circle_backed:
            return False
    elif yr < 2000:
        if nv < 1200 and not is_fav_dir and not is_circle_backed:
            return False
    elif yr < 2020:
        if nv < 2000 and not is_fav_dir and not is_circle_backed:
            return False
    else:
        # 2020–2026 anti-stub + anti-IMDb-brigading + playability gate!
        tmdb_id = int(row.tmdbId or 0)
        if tmdb_id <= 0 or len(ov_low) < 25:
            return False
        if not lang:
            return False
        if is_circle_backed:
            if nv < 800:
                return False
        elif not is_fav_dir:
            if yr >= 2026:
                # 2026 releases must have wide international release (playable on streaming/subtitles)
                if nv < 5000 or tv < 150 or aka_n < 15:
                    return False
            else:
                if nv < 2500 and not (nv >= 1500 and tv >= 120 and aka_n >= 15):
                    return False
                if tv < 65:
                    return False
            # Reject locally-brigaded non-major-cinema stubs with minimal international footprint
            if lang not in MAJOR_CINEMA_LANGS and (aka_n < 15 or tv < 200):
                return False
            # Reject 2020s sports/faith/regional biopics with low international release
            if ("Biography" in genres and "Sport" in genres) and aka_n < 15:
                return False
        else:
            if nv < 1000 or tv < 20:
                return False
    return True


def build_film_card(row: Any, top_genome_tags: str) -> str:
    """Construct rich natural-language cinephile card for pretrained BGE neural encoding."""
    parts = [f"{row.title} ({int(row.year)})."]
    meta_bits = []
    if row.production_countries:
        meta_bits.append(f"Country: {', '.join(str(row.production_countries).split(',')[:2])}")
    if row.original_language:
        meta_bits.append(f"Language: {row.original_language}")
    if row.directors:
        meta_bits.append(f"Director: {', '.join(str(row.directors).split(',')[:2])}")
    if row.writers:
        meta_bits.append(f"Writers: {', '.join(str(row.writers).split(',')[:2])}")
    if row.cinematographers:
        meta_bits.append(f"Cinematography: {str(row.cinematographers).split(',')[0]}")
    if row.cast:
        meta_bits.append(f"Cast: {', '.join(str(row.cast).split(',')[:4])}")
    if meta_bits:
        parts.append(" ".join(meta_bits) + ".")
    if row.genres:
        parts.append(f"Genres: {row.genres}.")
    kw_list = [k.strip() for k in str(row.keywords or "").split(",") if k.strip()][:10]
    if top_genome_tags:
        parts.append(f"Themes: {top_genome_tags}.")
    if kw_list:
        parts.append(f"Keywords: {', '.join(kw_list)}.")
    if row.tagline:
        parts.append(str(row.tagline).strip())
    if row.overview:
        parts.append(str(row.overview).strip()[:360])
    return " ".join(parts)


def compute_or_load_bge_embeddings(
    cache_dir: str,
    model_name: str,
    tconsts: list[str],
    cards: list[str],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Compute (or load cached) 384-dim L2-normalized BGE neural embeddings for all active films
    plus zero-shot cinephile mood prototype embeddings in the exact same vector space.
    """
    sig = hashlib.sha256((model_name + "|" + str(len(tconsts)) + "|" + tconsts[0] + "|" + tconsts[-1]).encode()).hexdigest()[:12]
    emb_cache = os.path.join(cache_dir, f"bge_emb_{sig}.npz")

    MOOD_PROTOTYPES = {
        "arthouse": (
            "International arthouse auteur cinema, festival laureate, poetic slow cinema, "
            "moral ambiguity, contemplative character study, formal rigor, psychological depth, "
            "humanist European, Japanese, Iranian, Korean, Romanian new wave masterpiece."
        ),
        "thriller": (
            "Tense gripping psychological thriller, film noir, neo-noir crime mystery, suspense, "
            "paranoia, detective investigation, moral trap, murder, conspiracy, high-stakes tension."
        ),
        "light_warm": (
            "Warm witty charming romantic comedy, humane breezy lighthearted dramedy, "
            "clever sparkling dialogue, playful humor, screwball comedy, uplifting joyful adventure, "
            "gentle satire, bittersweet feel-good slice of life."
        ),
        "bleak_dark": (
            "Devastating bleak harrowing tragic trauma, suffocating despair, genocide, war atrocity, "
            "terminal illness, suicide, misanthropic cruelty, psychological torment, horror, grief, anguish."
        ),
    }

    if os.path.exists(emb_cache):
        print(f"[cache] Loading BGE neural embeddings from {emb_cache}")
        d = np.load(emb_cache, allow_pickle=True)
        if len(d["tconsts"]) == len(tconsts) and list(d["tconsts"]) == tconsts:
            proto = {k: d[f"proto_{k}"] for k in MOOD_PROTOTYPES}
            return d["emb"].astype(np.float32), proto

    # Reuse per-tconst vectors from any existing cache file so small candidate-set tweaks take <2s
    existing_map: dict[str, np.ndarray] = {}
    proto_embs: dict[str, np.ndarray] = {}
    for prev_path in sorted(glob.glob(os.path.join(cache_dir, "bge_emb_*.npz")), key=os.path.getmtime, reverse=True):
        try:
            d = np.load(prev_path, allow_pickle=True)
            prev_tcs = d["tconsts"].tolist()
            prev_emb = d["emb"]
            for idx_p, tc_p in enumerate(prev_tcs):
                if tc_p not in existing_map:
                    existing_map[tc_p] = prev_emb[idx_p]
            if not proto_embs and all(f"proto_{k}" in d for k in MOOD_PROTOTYPES):
                proto_embs = {k: d[f"proto_{k}"].astype(np.float32) for k in MOOD_PROTOTYPES}
        except Exception:
            continue

    missing_idx = [i for i, tc in enumerate(tconsts) if tc not in existing_map]
    if not missing_idx and len(proto_embs) == len(MOOD_PROTOTYPES):
        emb = np.stack([existing_map[tc] for tc in tconsts]).astype(np.float32)
        save_kw = {"tconsts": np.array(tconsts, dtype=object), "emb": emb.astype(np.float16)}
        for k, v in proto_embs.items():
            save_kw[f"proto_{k}"] = v
        np.savez_compressed(emb_cache, **save_kw)
        print(f"[cache] Reassembled all {len(tconsts):,} BGE embeddings from existing cache into {emb_cache}")
        return emb, proto_embs

    from sentence_transformers import SentenceTransformer

    t0 = time.time()
    print(f"[neural] Encoding {len(missing_idx):,}/{len(cards):,} missing film cards with {model_name} on CPU...")
    torch.set_num_threads(max(1, os.cpu_count() or 4))
    enc = SentenceTransformer(model_name, device="cpu")
    enc.max_seq_length = 128

    if missing_idx:
        miss_cards = [cards[i] for i in missing_idx]
        miss_emb = enc.encode(
            miss_cards,
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        for idx_local, orig_i in enumerate(missing_idx):
            existing_map[tconsts[orig_i]] = miss_emb[idx_local]

    emb = np.stack([existing_map[tc] for tc in tconsts]).astype(np.float32)

    if len(proto_embs) != len(MOOD_PROTOTYPES):
        proto_embs = {}
        for k, text in MOOD_PROTOTYPES.items():
            proto_embs[k] = enc.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)

    save_kw = {"tconsts": np.array(tconsts, dtype=object), "emb": emb.astype(np.float16)}
    for k, v in proto_embs.items():
        save_kw[f"proto_{k}"] = v
    np.savez_compressed(emb_cache, **save_kw)
    print(f"[neural] Encoded {len(missing_idx):,} missing films in {time.time()-t0:.1f}s (total {len(cards):,})")
    return emb, proto_embs


# ==============================================================================
# 6. Multi-Modal PyTorch Neural Network (CinephileNet)
# ==============================================================================

class CinephileNet(nn.Module):
    """
    Multi-modal residual neural network tailored for N ~ 1,000 cinephile ratings:
      - Semantic Tower (BGE-384 + BGE similarity scalars -> 48 -> 16)
      - Collaborative/Tag Tower (EASE^R + Twins + SVD-64 + Genome-PCA + OOF CF/Genome -> 32 -> 16)
      - Auteur/Craft/Quality Tower (directors, writers, cast, quality, genres -> 24 -> 12)
      - Gated fusion + calibrated skip + dual output head:
          (1) calibrated predicted rating (Huber loss)
          (2) masterpiece probability P(rating >= 4.0★) (BCE + Pairwise Margin Ranking loss)
    """

    def __init__(self, d_sem: int, d_cf: int, d_meta: int, cf_enabled: bool = True):
        super().__init__()
        self.cf_enabled = cf_enabled
        self.sem_tower = nn.Sequential(
            nn.LayerNorm(d_sem),
            nn.Dropout(0.50),
            nn.Linear(d_sem, 48),
            nn.GELU(),
            nn.LayerNorm(48),
            nn.Dropout(0.35),
            nn.Linear(48, 16),
            nn.GELU(),
        )
        self.meta_tower = nn.Sequential(
            nn.LayerNorm(d_meta),
            nn.Dropout(0.25),
            nn.Linear(d_meta, 24),
            nn.GELU(),
            nn.LayerNorm(24),
            nn.Dropout(0.20),
            nn.Linear(24, 12),
            nn.GELU(),
        )
        fused_dim = 16 + 12
        if cf_enabled and d_cf > 0:
            self.cf_tower = nn.Sequential(
                nn.LayerNorm(d_cf),
                nn.Dropout(0.30),
                nn.Linear(d_cf, 32),
                nn.GELU(),
                nn.LayerNorm(32),
                nn.Dropout(0.25),
                nn.Linear(32, 16),
                nn.GELU(),
            )
            fused_dim += 16
        else:
            self.cf_tower = None

        self.gate = nn.Sequential(nn.Linear(fused_dim, fused_dim), nn.Sigmoid())
        self.head_shared = nn.Sequential(nn.Linear(fused_dim, 24), nn.GELU(), nn.Dropout(0.20))
        self.rating_head = nn.Linear(24, 1)
        self.masterpiece_head = nn.Linear(24, 1)
        skip_dim = d_meta + (d_cf if (cf_enabled and d_cf > 0) else 0)
        self.skip_rating = nn.Linear(skip_dim, 1)

    def forward(self, x_sem: torch.Tensor, x_cf: torch.Tensor, x_meta: torch.Tensor):
        h_sem = self.sem_tower(x_sem)
        h_meta = self.meta_tower(x_meta)
        if self.cf_tower is not None:
            h_cf = self.cf_tower(x_cf)
            h = torch.cat([h_sem, h_cf, h_meta], dim=-1)
            skip_in = torch.cat([x_cf, x_meta], dim=-1)
        else:
            h = torch.cat([h_sem, h_meta], dim=-1)
            skip_in = x_meta
        h = h * self.gate(h)
        z = self.head_shared(h)
        pred_r = self.rating_head(z).squeeze(-1) + 0.40 * self.skip_rating(skip_in).squeeze(-1)
        logit_m = self.masterpiece_head(z).squeeze(-1)
        return pred_r, logit_m


def train_cinephile_net_ensemble(
    X_sem_tr: np.ndarray, X_cf_tr: np.ndarray, X_meta_tr: np.ndarray,
    y_tr: np.ndarray, y_high_tr: np.ndarray,
    X_sem_va: np.ndarray, X_cf_va: np.ndarray, X_meta_va: np.ndarray,
    X_sem_te: np.ndarray | None = None, X_cf_te: np.ndarray | None = None, X_meta_te: np.ndarray | None = None,
    cf_enabled: bool = True,
    n_seeds: int = 5,
    epochs: int = 75,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Train multi-seed CinephileNet with Huber + BCE + Pairwise Margin Ranking loss."""
    y_mean = float(y_tr.mean())
    y_std = float(max(y_tr.std(), 0.5))
    yt_norm = torch.tensor((y_tr - y_mean) / y_std, dtype=torch.float32)
    yh_t = torch.tensor(y_high_tr, dtype=torch.float32)

    s_tr = torch.tensor(X_sem_tr, dtype=torch.float32)
    c_tr = torch.tensor(X_cf_tr, dtype=torch.float32)
    m_tr = torch.tensor(X_meta_tr, dtype=torch.float32)

    s_va = torch.tensor(X_sem_va, dtype=torch.float32)
    c_va = torch.tensor(X_cf_va, dtype=torch.float32)
    m_va = torch.tensor(X_meta_va, dtype=torch.float32)

    if X_sem_te is not None:
        s_te = torch.tensor(X_sem_te, dtype=torch.float32)
        c_te = torch.tensor(X_cf_te, dtype=torch.float32)
        m_te = torch.tensor(X_meta_te, dtype=torch.float32)

    y_raw_t = torch.tensor(y_tr, dtype=torch.float32)
    pos_weight = torch.tensor([min(4.5, max(1.0, (len(y_tr) - y_high_tr.sum()) / max(y_high_tr.sum(), 1.0)))])

    va_preds_r, va_preds_p = [], []
    te_preds_r, te_preds_p = [], []
    N = len(y_tr)
    torch.set_num_threads(1)

    for seed in range(n_seeds):
        torch.manual_seed(1337 + seed * 97)
        rng = np.random.default_rng(1337 + seed * 97)
        net = CinephileNet(X_sem_tr.shape[1], X_cf_tr.shape[1], X_meta_tr.shape[1], cf_enabled=cf_enabled)
        opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=4.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

        net.train()
        bs = 128
        for ep in range(epochs):
            perm = rng.permutation(N)
            for start in range(0, N, bs):
                idx = perm[start:start + bs]
                if len(idx) < 8:
                    continue
                opt.zero_grad()
                pr, lm = net(s_tr[idx], c_tr[idx], m_tr[idx])
                loss_r = F.huber_loss(pr, yt_norm[idx], delta=1.0)
                loss_m = F.binary_cross_entropy_with_logits(lm, yh_t[idx], pos_weight=pos_weight)

                # Vectorized in-batch all-pairs ranking loss (high >=4.0 vs low <=2.5) with zero extra forward passes!
                yb = y_raw_t[idx]
                p_mask = yb >= 4.0
                n_mask = yb <= 2.5
                if p_mask.any() and n_mask.any():
                    diff = pr[p_mask].unsqueeze(1) - pr[n_mask].unsqueeze(0)
                    loss_rank = F.relu(1.15 - diff).mean()
                else:
                    loss_rank = torch.tensor(0.0)

                loss = loss_r + 0.25 * loss_m + 0.24 * loss_rank
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
                opt.step()
            sched.step()

        net.eval()
        with torch.no_grad():
            pr_va, lm_va = net(s_va, c_va, m_va)
            va_preds_r.append((pr_va.numpy() * y_std + y_mean).astype(np.float32))
            va_preds_p.append(torch.sigmoid(lm_va).numpy().astype(np.float32))
            if X_sem_te is not None:
                tr_list, tp_list = [], []
                for start in range(0, len(s_te), 2048):
                    pr_t, lm_t = net(s_te[start:start + 2048], c_te[start:start + 2048], m_te[start:start + 2048])
                    tr_list.append((pr_t.numpy() * y_std + y_mean).astype(np.float32))
                    tp_list.append(torch.sigmoid(lm_t).numpy().astype(np.float32))
                te_preds_r.append(np.concatenate(tr_list))
                te_preds_p.append(np.concatenate(tp_list))

    va_r = np.mean(va_preds_r, axis=0)
    va_p = np.mean(va_preds_p, axis=0)
    if X_sem_te is not None:
        return va_r, va_p, np.mean(te_preds_r, axis=0), np.mean(te_preds_p, axis=0)
    return va_r, va_p, None, None


# ==============================================================================
# 7. Fast Pre-Parsed Entity & Multi-Modal Feature Builder (NO Year Feature!)
# ==============================================================================

GENRE_LIST = [
    "Action", "Adventure", "Animation", "Biography", "Comedy", "Crime", "Documentary",
    "Drama", "Family", "Fantasy", "Film-Noir", "History", "Horror", "Music", "Musical",
    "Mystery", "Romance", "Sci-Fi", "Sport", "Thriller", "War", "Western",
]


def parse_csv_items(s: str, limit: int = 4) -> list[str]:
    if not s:
        return []
    return [x.strip() for x in str(s).split(",") if x.strip()][:limit]


def preparse_entities(df: pd.DataFrame) -> dict[str, list[list[str]]]:
    """Pre-parse CSV entity columns ONCE so 5-fold CV + candidate scoring runs in seconds."""
    specs = [
        ("directors", 2), ("writers", 3), ("cinematographers", 2), ("cast", 5),
        ("production_countries", 3), ("original_language", 1), ("production_companies", 4), ("genres", 4),
    ]
    return {col: [parse_csv_items(v, lim) for v in df[col].tolist()] for col, lim in specs}


def fit_entity_aff_parsed(
    parsed_list: list[list[str]],
    residuals: np.ndarray,
    prior_m: float,
    min_count: int = 1,
    max_abs: float = 1.5,
) -> dict[str, tuple[float, int]]:
    sums: dict[str, float] = collections.defaultdict(float)
    cnts: dict[str, int] = collections.defaultdict(int)
    for ents, res in zip(parsed_list, residuals):
        r = float(res)
        for e in ents:
            sums[e] += r
            cnts[e] += 1
    out: dict[str, tuple[float, int]] = {}
    for e, c in cnts.items():
        if c >= min_count:
            w = float(np.clip(sums[e] / (c + prior_m), -max_abs, max_abs))
            out[e] = (w, c)
    return out


def score_entity_parsed(
    parsed_list: list[list[str]],
    aff: dict[str, tuple[float, int]],
    is_same_train: bool = False,
    tr_residuals: np.ndarray | None = None,
    prior_m: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast entity target encoding with exact leave-one-out subtraction when scoring training rows!"""
    n = len(parsed_list)
    mean_arr = np.zeros(n, dtype=np.float32)
    max_arr = np.zeros(n, dtype=np.float32)
    for i, ents in enumerate(parsed_list):
        if not ents:
            continue
        hits = []
        for e in ents:
            info = aff.get(e)
            if info is None:
                continue
            w, c = info
            if is_same_train and tr_residuals is not None:
                # Exact LOO to prevent target encoding overfitting inside training fold!
                if c <= 1:
                    continue
                s = w * (c + prior_m) - float(tr_residuals[i])
                w = s / ((c - 1) + prior_m)
            hits.append(w)
        if hits:
            mean_arr[i] = float(np.mean(hits))
            max_arr[i] = float(hits[int(np.argmax(np.abs(hits)))])
    return mean_arr, max_arr


def precompute_static_scalars(df: pd.DataFrame) -> np.ndarray:
    """Precompute quality/popularity/craft/genre scalars ONCE (ZERO raw year or decade features!)."""
    imdb_r = df["imdbRating"].to_numpy(dtype=np.float32)
    nv_raw = df["numVotes"].to_numpy(dtype=np.float32)
    log_votes = np.log1p(nv_raw)
    tmdb_raw = df["tmdb_rating"].to_numpy(dtype=np.float32)
    tmdb_r = np.where(np.isfinite(tmdb_raw) & (tmdb_raw > 0), tmdb_raw, imdb_r).astype(np.float32)
    tmdb_v = np.log1p(df["tmdb_votes"].fillna(0).to_numpy(dtype=np.float32))
    imdb_bayes = (nv_raw * imdb_r + 2500.0 * 6.7) / (nv_raw + 2500.0)
    imdb_tmdb_diff = imdb_r - tmdb_r
    runtime = np.clip(df["runtime"].fillna(105).to_numpy(dtype=np.float32), 60, 260) / 100.0
    aka_log = np.log1p(df["aka_region_count"].fillna(0).to_numpy(dtype=np.float32))
    log_budget = np.log1p(df["budget"].fillna(0).to_numpy(dtype=np.float32))
    has_budget = (df["budget"].fillna(0) > 0).to_numpy(dtype=np.float32)
    is_non_en = (df["original_language"].fillna("en").str.lower() != "en").to_numpy(dtype=np.float32)
    prestige_ratio = (imdb_r - 6.5) / np.maximum(log_votes - 5.5, 1.0)
    g_hot = np.zeros((len(df), len(GENRE_LIST)), dtype=np.float32)
    g_idx_map = {g: j for j, g in enumerate(GENRE_LIST)}
    for i, gs in enumerate(df["genres"].tolist()):
        for g in str(gs).split(","):
            j = g_idx_map.get(g.strip())
            if j is not None:
                g_hot[i, j] = 1.0
    return np.column_stack([
        imdb_r, imdb_bayes, log_votes, tmdb_r, tmdb_v, imdb_tmdb_diff, runtime,
        aka_log, log_budget, has_budget, is_non_en, prestige_ratio, g_hot,
    ]).astype(np.float32)


def build_fold_blocks(
    tr_idx_local: np.ndarray,
    tr_y: np.ndarray,
    tr_resid: np.ndarray,
    tr_parsed_all: dict[str, list[list[str]]],
    tr_bge_all: np.ndarray,
    tr_svd_all: np.ndarray,
    tr_gen_all: np.ndarray,
    tr_static_all: np.ndarray,
    tr_df_all: pd.DataFrame,
    eval_parsed: dict[str, list[list[str]]],
    eval_bge: np.ndarray,
    eval_svd: np.ndarray,
    eval_gen: np.ndarray,
    eval_static: np.ndarray,
    eval_df: pd.DataFrame,
    eval_twin_z: np.ndarray,
    eval_twin_l: np.ndarray,
    eval_twin_c: np.ndarray,
    proto_embs: dict[str, np.ndarray],
    svd_pca: PCA,
    gen_pca: PCA,
    is_train_self: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build leak-free (X_sem, X_cf, X_meta) matrices with exact LOO on training self-rows."""
    tr_p = {k: [v[i] for i in tr_idx_local] for k, v in tr_parsed_all.items()}
    tr_bge = tr_bge_all[tr_idx_local]
    tr_svd = tr_svd_all[tr_idx_local]
    tr_gen = tr_gen_all[tr_idx_local]

    # Heavy shrinkage on country/language (prior_m=18/20) so loving 4 Ceylan films boosts Ceylan, not random Turkish biopics!
    dir_aff = fit_entity_aff_parsed(tr_p["directors"], tr_resid, prior_m=2.2, max_abs=1.2)
    wri_aff = fit_entity_aff_parsed(tr_p["writers"], tr_resid, prior_m=2.8, max_abs=1.0)
    dop_aff = fit_entity_aff_parsed(tr_p["cinematographers"], tr_resid, prior_m=2.5, max_abs=0.8)
    cast_aff = fit_entity_aff_parsed(tr_p["cast"], tr_resid, prior_m=3.5, max_abs=0.8)
    ctry_aff = fit_entity_aff_parsed(tr_p["production_countries"], tr_resid, prior_m=18.0, max_abs=0.45)
    lang_aff = fit_entity_aff_parsed(tr_p["original_language"], tr_resid, prior_m=20.0, max_abs=0.40)
    comp_aff = fit_entity_aff_parsed(tr_p["production_companies"], tr_resid, prior_m=5.0, max_abs=0.60)
    gen_aff = fit_entity_aff_parsed(tr_p["genres"], tr_resid, prior_m=10.0, max_abs=0.60)

    r_loo = tr_resid if is_train_self else None
    d_mean, d_max = score_entity_parsed(eval_parsed["directors"], dir_aff, is_train_self, r_loo, 2.2)
    w_mean, _ = score_entity_parsed(eval_parsed["writers"], wri_aff, is_train_self, r_loo, 2.8)
    dop_mean, _ = score_entity_parsed(eval_parsed["cinematographers"], dop_aff, is_train_self, r_loo, 2.5)
    cast_mean, _ = score_entity_parsed(eval_parsed["cast"], cast_aff, is_train_self, r_loo, 3.5)
    ctry_mean, _ = score_entity_parsed(eval_parsed["production_countries"], ctry_aff, is_train_self, r_loo, 18.0)
    lang_mean, _ = score_entity_parsed(eval_parsed["original_language"], lang_aff, is_train_self, r_loo, 20.0)
    comp_mean, _ = score_entity_parsed(eval_parsed["production_companies"], comp_aff, is_train_self, r_loo, 5.0)
    genre_mean, _ = score_entity_parsed(eval_parsed["genres"], gen_aff, is_train_self, r_loo, 10.0)

    # BGE semantic similarities
    mp_mask = tr_y >= 4.5
    hi_mask = tr_y >= 4.0
    lo_mask = tr_y <= 2.0

    def centroid(vecs: np.ndarray) -> np.ndarray:
        c = vecs.mean(axis=0)
        return c / max(float(np.linalg.norm(c)), 1e-6)

    c_mp = centroid(tr_bge[mp_mask]) if mp_mask.sum() >= 3 else centroid(tr_bge[hi_mask])
    c_hi = centroid(tr_bge[hi_mask])
    c_lo = centroid(tr_bge[lo_mask])

    sim_mp = eval_bge @ c_mp
    sim_hi = eval_bge @ c_hi
    sim_lo = eval_bge @ c_lo
    sim_contrast = sim_hi - sim_lo

    sim_mat = eval_bge @ tr_bge.T
    if is_train_self:
        np.fill_diagonal(sim_mat, -1.0)
    top_k = 15
    top_idx = np.argpartition(-sim_mat, top_k, axis=1)[:, :top_k]
    top_sims = np.take_along_axis(sim_mat, top_idx, axis=1)
    top_w = np.exp(np.clip((top_sims - 0.55) * 14.0, -10.0, 10.0))
    bge_knn_y = (top_w * tr_y[top_idx]).sum(axis=1) / np.maximum(top_w.sum(axis=1), 1e-6)

    hi_sims = sim_mat[:, hi_mask]
    lo_sims = sim_mat[:, lo_mask]
    top5_hi = np.partition(hi_sims, -5, axis=1)[:, -5:].mean(axis=1)
    top5_lo = np.partition(lo_sims, -5, axis=1)[:, -5:].mean(axis=1)

    proto_art = eval_bge @ proto_embs["arthouse"]
    proto_thr = eval_bge @ proto_embs["thriller"]
    proto_lit = eval_bge @ proto_embs["light_warm"]
    proto_blk = eval_bge @ proto_embs["bleak_dark"]

    X_meta = np.column_stack([
        d_mean, d_max, w_mean, dop_mean, cast_mean, ctry_mean, lang_mean, comp_mean, genre_mean,
        sim_mp, sim_hi, sim_lo, sim_contrast, bge_knn_y, top5_hi, top5_lo, top5_hi - top5_lo,
        proto_art, proto_thr, proto_lit, proto_blk,
        eval_static,
    ]).astype(np.float32)

    # Collaborative Filtering + Clean Tag Genome block
    ease_z = eval_df["ease_z"].to_numpy(dtype=np.float32)
    ease_l = eval_df["ease_l"].to_numpy(dtype=np.float32)
    ml_cnt = eval_df["ml_count"].to_numpy(dtype=np.float32)
    ml_mean = eval_df["ml_mean"].to_numpy(dtype=np.float32)
    has_ml = (ml_cnt > 0).astype(np.float32)
    imdb_r = eval_df["imdbRating"].to_numpy(dtype=np.float32)
    ml_mean_fill = np.where(has_ml > 0, ml_mean, imdb_r / 2.0).astype(np.float32)
    has_gen = (np.linalg.norm(eval_gen, axis=1) > 0.01).astype(np.float32)

    svd_tr_hi = tr_svd[hi_mask & (np.linalg.norm(tr_svd, axis=1) > 0.01)]
    svd_tr_lo = tr_svd[lo_mask & (np.linalg.norm(tr_svd, axis=1) > 0.01)]
    svd_sim_hi = (eval_svd @ centroid(svd_tr_hi)) if len(svd_tr_hi) > 3 else np.zeros(len(eval_df), dtype=np.float32)
    svd_sim_lo = (eval_svd @ centroid(svd_tr_lo)) if len(svd_tr_lo) > 3 else np.zeros(len(eval_df), dtype=np.float32)

    gen_tr_hi = tr_gen[hi_mask & (np.linalg.norm(tr_gen, axis=1) > 0.01)]
    gen_tr_lo = tr_gen[lo_mask & (np.linalg.norm(tr_gen, axis=1) > 0.01)]
    eval_gen_n = eval_gen / np.maximum(np.linalg.norm(eval_gen, axis=1, keepdims=True), 1e-6)
    gen_sim_hi = (eval_gen_n @ centroid(gen_tr_hi / np.maximum(np.linalg.norm(gen_tr_hi, axis=1, keepdims=True), 1e-6))) if len(gen_tr_hi) > 3 else np.zeros(len(eval_df), dtype=np.float32)
    gen_sim_lo = (eval_gen_n @ centroid(gen_tr_lo / np.maximum(np.linalg.norm(gen_tr_lo, axis=1, keepdims=True), 1e-6))) if len(gen_tr_lo) > 3 else np.zeros(len(eval_df), dtype=np.float32)

    svd_p = svd_pca.transform(eval_svd).astype(np.float32)
    gen_p = gen_pca.transform(eval_gen).astype(np.float32)

    X_cf = np.column_stack([
        ease_z, ease_l, eval_twin_z, eval_twin_l, np.log1p(eval_twin_c),
        ml_mean_fill, np.log1p(ml_cnt), has_ml, has_gen,
        svd_sim_hi, svd_sim_lo, svd_sim_hi - svd_sim_lo,
        gen_sim_hi, gen_sim_lo, gen_sim_hi - gen_sim_lo,
        svd_p, gen_p,
    ]).astype(np.float32)

    return eval_bge.astype(np.float32), X_cf, X_meta


# ==============================================================================
# 8. Evaluation Metrics & Constrained Meta-Stacking
# ==============================================================================

def ndcg_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int = 50) -> float:
    order = np.argsort(-y_score)[:k]
    gains = np.maximum(y_true[order] - 2.0, 0.0)
    discounts = np.log2(np.arange(2, len(gains) + 2))
    dcg = float(np.sum((2.0 ** gains - 1.0) / discounts))
    ideal = np.sort(np.maximum(y_true - 2.0, 0.0))[::-1][:k]
    idcg = float(np.sum((2.0 ** ideal - 1.0) / discounts))
    return dcg / max(idcg, 1e-9)


def evaluate_preds(y_true: np.ndarray, y_pred: np.ndarray, years: np.ndarray, label: str) -> dict[str, Any]:
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    r = float(pearsonr(y_true, y_pred)[0])
    rho = float(spearmanr(y_true, y_pred)[0])
    n10 = max(1, len(y_true) // 10)
    top_idx = np.argsort(-y_pred)[:n10]
    hit35 = float(np.mean(y_true[top_idx] >= 3.5))
    hit40 = float(np.mean(y_true[top_idx] >= 4.0))
    top_avg = float(np.mean(y_true[top_idx]))
    ndcg50 = ndcg_at_k(y_true, y_pred, k=50)

    dec_rhos = {}
    for dname, lo, hi in [("classic", 1900, 1979), ("80s-90s", 1980, 1999), ("2000s", 2000, 2009), ("2010s", 2010, 2019), ("2020s", 2020, 2026)]:
        mask = (years >= lo) & (years <= hi)
        if mask.sum() >= 20:
            dec_rhos[dname] = float(spearmanr(y_true[mask], y_pred[mask])[0])
    avg_within_rho = float(np.mean(list(dec_rhos.values()))) if dec_rhos else 0.0

    print(
        f"  [{label:26s}] RMSE={rmse:.3f} MAE={mae:.3f} r={r:.3f} rho={rho:.3f} | "
        f"Top10% >=3.5={hit35*100:4.1f}% >=4.0={hit40*100:4.1f}% avg={top_avg:.2f} NDCG@50={ndcg50:.3f} | "
        f"WithinDec-rho={avg_within_rho:.3f} (2010s:{dec_rhos.get('2010s',0):.3f} 2020s:{dec_rhos.get('2020s',0):.3f})"
    )
    return {
        "rmse": rmse, "mae": mae, "pearson": r, "spearman": rho,
        "topDecileHitRate": hit35, "topDecileMasterpieceRate": hit40,
        "topDecileAvgRating": top_avg, "ndcg50": ndcg50,
        "withinDecadeSpearman": avg_within_rho, "decadeSpearman": dec_rhos,
    }


def fit_simplex_stacker(OOF: np.ndarray, y: np.ndarray, l2: float = 0.01) -> np.ndarray:
    k = OOF.shape[1]

    def obj(w):
        pred = OOF @ w
        mse = float(np.mean((y - pred) ** 2))
        return mse + l2 * float(np.sum((w - 1.0 / k) ** 2))

    res = minimize(
        obj,
        x0=np.ones(k) / k,
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        method="SLSQP",
    )
    w = np.maximum(res.x, 0.0)
    return w / np.sum(w)


# ==============================================================================
# 9. Mood & Decade Curation + Crisp Bilingual Explanations
# ==============================================================================

ARTHOUSE_COUNTRIES = {
    "France", "Italy", "Japan", "Iran", "South Korea", "Sweden", "Poland", "Romania",
    "Turkey", "Germany", "West Germany", "Spain", "Greece", "Denmark", "Norway", "Finland",
    "Taiwan", "Hong Kong", "China", "Russia", "Soviet Union", "Hungary", "Czech Republic",
    "Czechoslovakia", "Austria", "Belgium", "Portugal", "Mexico", "Argentina", "Brazil",
}


def pick_clean_traits(
    row: Any,
    genome_row: np.ndarray | None,
    genome_tags: list[str],
    pos_tag_weights: dict[str, float],
    max_traits: int = 2,
) -> list[str]:
    scored: list[tuple[float, str]] = []
    if genome_row is not None and float(np.max(genome_row)) > 0.2:
        top_idx = np.argsort(-genome_row)[:20]
        for idx in top_idx:
            rel = float(genome_row[idx])
            if rel < 0.45:
                break
            tag = genome_tags[idx]
            w = pos_tag_weights.get(tag, 0.0)
            if w > 0.04:
                scored.append((rel * (0.5 + w), tag))
        if not scored:
            for idx in top_idx[:5]:
                if float(genome_row[idx]) >= 0.65:
                    scored.append((float(genome_row[idx]), genome_tags[idx]))

    if len(scored) < max_traits and row.keywords:
        seen = {t for _, t in scored}
        for kw in str(row.keywords).split(","):
            k = kw.strip().lower()
            if k not in seen and is_clean_tag(k) and len(k.split()) <= 3:
                scored.append((0.35, k))
                seen.add(k)
                if len(scored) >= 4:
                    break

    scored.sort(key=lambda x: -x[0])
    return [t for _, t in scored[:max_traits]]


def format_reasons(
    pred_rating: float,
    mp_prob: float,
    director: str,
    is_fav_dir: bool,
    twin_cnt: int,
    twin_love: int,
    traits: list[str],
    similar_loved: list[dict[str, Any]],
    imdb_rating: float,
    country: str,
    circle_cnt: int = 0,
    circle_avg: float = 0.0,
) -> tuple[str, str]:
    en_bits = [f"Pred {pred_rating:.1f}★"]
    fa_bits = [f"پیش‌بینی {pred_rating:.1f}★"]

    if circle_cnt >= 2 and circle_avg > 0:
        en_bits.append(f"{circle_cnt} followed avg {circle_avg:.1f}★")
        fa_bits.append(f"{circle_cnt} فالوئینگ: ★{circle_avg:.1f}")
    elif twin_cnt >= 10 and twin_love >= 60:
        en_bits.append(f"{twin_love}% of {twin_cnt} twins")
        fa_bits.append(f"{twin_love}٪ از {twin_cnt} هم‌سلیقه")
    elif mp_prob >= 0.45:
        en_bits.append(f"{int(round(mp_prob * 100))}% hit match")
        fa_bits.append(f"{int(round(mp_prob * 100))}٪ تطبیق شاهکار")

    if is_fav_dir and director:
        en_bits.append(f"fav dir: {director}")
        fa_bits.append(f"کارگردان محبوب: {director}")

    if similar_loved:
        sl = similar_loved[0]
        en_bits.append(f"near {sl['title']} ({sl['year']})")
        fa_bits.append(f"هم‌حس با {sl['title']}")

    if traits:
        en_bits.append("traits: " + ", ".join(traits[:2]))
        fa_bits.append("حال‌وهوا: " + "، ".join(traits[:2]))
    elif country and len(en_bits) < 3:
        en_bits.append(f"{country} · IMDb {imdb_rating:.1f}")
        fa_bits.append(f"سینمای {country} · IMDb {imdb_rating:.1f}")
    elif len(en_bits) < 3:
        en_bits.append(f"IMDb {imdb_rating:.1f}")
        fa_bits.append(f"IMDb {imdb_rating:.1f}")

    return " · ".join(fa_bits[:4]), " · ".join(en_bits[:4])


def curate_era_balanced(
    df_sub: pd.DataFrame,
    score_col: str,
    target_n: int,
    era_quotas: dict[str, int],
    max_per_dir: int = 2,
    max_per_dir_top: int = 2,
) -> list[int]:
    """Interleave top picks across all 7 era buckets with strict director diversity caps."""
    buckets: dict[str, list[int]] = {}
    for era in era_quotas:
        sub = df_sub[df_sub["era7"] == era].sort_values(score_col, ascending=False)
        buckets[era] = sub.index.tolist()

    selected: list[int] = []
    used_idx: set[int] = set()
    dir_cnt: dict[str, int] = collections.defaultdict(int)
    era_taken: dict[str, int] = collections.defaultdict(int)
    ptrs = {era: 0 for era in era_quotas}

    # Interleaving order showcasing modern + classic + 1970s/80s/90s/00s immediately in top rows!
    era_order = [e for e in ("pre1970", "2020s", "1990s", "2010s", "1970s", "2000s", "1980s") if e in era_quotas]

    def can_take(idx: int) -> bool:
        if idx in used_idx:
            return False
        d = df_sub.at[idx, "primary_director"]
        cap = max_per_dir_top if len(selected) < 40 else max_per_dir
        if d and dir_cnt[d] >= cap:
            return False
        return True

    def take(idx: int, era: str):
        selected.append(idx)
        used_idx.add(idx)
        era_taken[era] += 1
        d = df_sub.at[idx, "primary_director"]
        if d:
            dir_cnt[d] += 1

    progressed = True
    while len(selected) < target_n and progressed:
        progressed = False
        for era in era_order:
            if len(selected) >= target_n:
                break
            if era_taken[era] >= era_quotas[era]:
                continue
            lst = buckets[era]
            while ptrs[era] < len(lst):
                idx = lst[ptrs[era]]
                ptrs[era] += 1
                if can_take(idx):
                    take(idx, era)
                    progressed = True
                    break

    if len(selected) < target_n:
        for idx in df_sub.sort_values(score_col, ascending=False).index.tolist():
            if len(selected) >= target_n:
                break
            if can_take(idx):
                take(idx, df_sub.at[idx, "era7"])

    return selected


# ==============================================================================
# 10. Main End-to-End Pipeline
# ==============================================================================

def main():
    ap = argparse.ArgumentParser(description="Train Cinephile Neural Recommender v6 (Multi-Modal + Letterboxd Circle)")
    ap.add_argument("--profile", default="letterboxd/reza_mohammadi.json")
    ap.add_argument("--following", default="")
    ap.add_argument("--rss", default="")
    ap.add_argument("--data-dir", default="/tmp/ml_work/data")
    ap.add_argument("--cache-dir", default="/tmp/ml_work/cache")
    ap.add_argument("--out", default="letterboxd/reza_mohammadi_model.json")
    ap.add_argument("--emb-model", default="BAAI/bge-small-en-v1.5")
    args = ap.parse_args()

    t_start = time.time()
    profile = load_user_profile(args.profile, args.rss or None)
    following_data = load_following_data(args.following or None)
    df, aka_map = build_or_load_universe(args.data_dir, args.cache_dir, profile, following_data)
    matched_ratings, excl_tconsts, excl_tmdb_ids, excl_norm_titles, excl_dir_titles = match_profile_to_universe(
        df, aka_map, profile
    )

    cf = compute_or_load_cf(args.data_dir, args.cache_dir, df, matched_ratings)
    circle = match_following_to_universe(df, aka_map, following_data)
    has_circle_data = circle is not None

    mids_col = df["ml32Id"].tolist()
    for col, sk, vk, dft in [
        ("ease_z", "ease_mids", "ease_z_scores", 0.0),
        ("ease_l", "ease_mids", "ease_l_scores", 0.0),
        ("ml_count", "ml_all_mids", "ml_count", 0),
        ("ml_mean", "ml_all_mids", "ml_mean", 0.0),
        ("twin_count", "ml_all_mids", "twin_count", 0),
        ("twin_z", "ml_all_mids", "twin_z_shrunk", 0.0),
        ("twin_love_raw", "ml_all_mids", "twin_love_raw", 0.0),
        ("twin_love_shrunk", "ml_all_mids", "twin_love_shrunk", 0.40),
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

    svd_idx_map = {int(m): i for i, m in enumerate(cf["svd_mids"].tolist())}

    # Preliminary favorite directors & loved collections for candidate filter
    train_mask_full = df["tconst"].isin(matched_ratings)
    tr_prelim = df[train_mask_full].copy()
    tr_prelim["user_rating"] = tr_prelim["tconst"].map(lambda tc: matched_ratings[tc]["rating"])
    tr_prelim_p = preparse_entities(tr_prelim)
    tr_prelim_resid = tr_prelim["user_rating"].to_numpy(dtype=np.float32) - float(tr_prelim["user_rating"].mean())
    prelim_dir_aff = fit_entity_aff_parsed(tr_prelim_p["directors"], tr_prelim_resid, prior_m=2.0)
    fav_directors_set = {d for d, (w, c) in prelim_dir_aff.items() if w >= 0.30 and c >= 2}
    loved_collections = set(
        int(x) for x in tr_prelim[tr_prelim["user_rating"] >= 4.0]["collection_id"].unique() if x and int(x) > 0
    )

    print("[filter] Applying clean candidate hygiene filter...")
    cand_flags = np.zeros(len(df), dtype=bool)
    for i, row in enumerate(df.itertuples(index=False)):
        tc = row.tconst
        if tc in excl_tconsts or (row.tmdbId and int(row.tmdbId) in excl_tmdb_ids):
            continue
        nt = norm_title(row.title)
        no = norm_title(row.originalTitle)
        na = norm_title_no_art(row.title)
        fdir = norm_title(str(row.directors or "").split(",")[0])
        yr = int(row.year)
        if (
            nt in excl_norm_titles
            or f"{nt}:{yr}" in excl_norm_titles
            or (no and no in excl_norm_titles)
            or (f"na:{na}:{yr}" in excl_norm_titles)
            or (fdir and na and (fdir, na) in excl_dir_titles)
        ):
            continue
        if is_clean_candidate(row, fav_directors_set, loved_collections):
            cand_flags[i] = True

    active_mask = train_mask_full.to_numpy() | cand_flags
    active_df = df[active_mask].copy().reset_index(drop=True)
    active_is_train = active_df["tconst"].isin(matched_ratings).to_numpy()
    active_is_cand = (~active_is_train) & (~active_df["tconst"].isin(excl_tconsts).to_numpy())
    print(f"[universe] Active set: {len(active_df):,} films (train={active_is_train.sum():,}, candidates={active_is_cand.sum():,})")

    gen_mid_map, gen_mat_all, clean_genome_tags = load_clean_genome(args.data_dir, args.cache_dir, active_df)
    active_gen = np.zeros((len(active_df), len(clean_genome_tags)), dtype=np.float32)
    for i, m25 in enumerate(active_df["ml25Id"].tolist()):
        ridx = gen_mid_map.get(int(m25))
        if ridx is not None:
            active_gen[i] = gen_mat_all[ridx]

    svd_emb_all = cf["svd_item_emb"]
    active_svd = np.zeros((len(active_df), svd_emb_all.shape[1]), dtype=np.float32)
    for i, m32 in enumerate(active_df["ml32Id"].tolist()):
        sidx = svd_idx_map.get(int(m32))
        if sidx is not None:
            active_svd[i] = svd_emb_all[sidx]

    top_g_strings = []
    for i in range(len(active_df)):
        grow = active_gen[i]
        if float(grow.max()) > 0.35:
            tidx = np.argsort(-grow)[:6]
            tags = [clean_genome_tags[j] for j in tidx if grow[j] >= 0.45]
            top_g_strings.append(", ".join(tags))
        else:
            top_g_strings.append("")

    cards = [build_film_card(row, tg) for row, tg in zip(active_df.itertuples(index=False), top_g_strings)]
    active_bge, proto_embs = compute_or_load_bge_embeddings(
        args.cache_dir, args.emb_model, active_df["tconst"].tolist(), cards
    )

    tr_indices = np.where(active_is_train)[0]
    cand_indices = np.where(active_is_cand)[0]
    tr_df = active_df.iloc[tr_indices].reset_index(drop=True)
    cand_df = active_df.iloc[cand_indices].reset_index(drop=True)
    tr_bge, cand_bge = active_bge[tr_indices], active_bge[cand_indices]
    tr_svd, cand_svd = active_svd[tr_indices], active_svd[cand_indices]
    tr_gen, cand_gen = active_gen[tr_indices], active_gen[cand_indices]

    # Pre-parse entity columns & static scalars ONCE!
    tr_parsed = preparse_entities(tr_df)
    cand_parsed = preparse_entities(cand_df)
    tr_static = precompute_static_scalars(tr_df)
    cand_static = precompute_static_scalars(cand_df)

    y_raw = np.array([matched_ratings[tc]["rating"] for tc in tr_df["tconst"]], dtype=np.float32)
    y_liked = np.array([1.0 if matched_ratings[tc]["liked"] else 0.0 for tc in tr_df["tconst"]], dtype=np.float32)
    y_high = ((y_raw >= 4.0) | (y_liked > 0.5)).astype(np.float32)
    tr_years = tr_df["year"].to_numpy(dtype=np.int32)
    tr_decades = np.array([decade_bucket(int(y)) for y in tr_years])
    tr_tconsts_all = tr_df["tconst"].tolist()
    cand_tconsts_all = cand_df["tconst"].tolist()
    global_mean = float(y_raw.mean())

    dec_raw_means = {
        d: (float(y_raw[tr_decades == d].mean()) if (tr_decades == d).sum() > 0 else global_mean)
        for d in ("classic", "1980s", "1990s", "2000s", "2010s", "2020s")
    }
    print(f"\n[stats] Training set N={len(tr_df)} | mean={global_mean:.3f} std={float(y_raw.std()):.3f} | >=4.0★={int((y_raw>=4.0).sum())} ({(y_raw>=4.0).mean()*100:.1f}%)")

    # ==========================================================================
    # Strict 5-Fold Stratified CV on TRUE UNCORRUPTED RATINGS (NO YEAR FEATURE!)
    # ==========================================================================
    strata = [
        f"{'hi' if r >= 4.0 else ('mid' if r >= 3.0 else 'lo')}_{'mod' if y >= 2010 else 'old'}"
        for r, y in zip(y_raw, tr_years)
    ]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    N_tr, N_cand = len(tr_df), len(cand_df)

    # Regime C1 & C2: Exact v5 No-Circle Fallback (Full ML CF + Cold-Start Neural)
    oof_nc_net = np.zeros(N_tr, dtype=np.float32)
    oof_nc_prob = np.zeros(N_tr, dtype=np.float32)
    oof_nc_cf = np.zeros(N_tr, dtype=np.float32)
    oof_nc_svr = np.zeros(N_tr, dtype=np.float32)
    oof_nc_et = np.zeros(N_tr, dtype=np.float32)
    oof_nc_lgb = np.zeros(N_tr, dtype=np.float32)
    oof_nc_lgb_prob = np.zeros(N_tr, dtype=np.float32)

    oof_cs_net = np.zeros(N_tr, dtype=np.float32)
    oof_cs_prob = np.zeros(N_tr, dtype=np.float32)
    oof_cs_svr = np.zeros(N_tr, dtype=np.float32)
    oof_cs_et = np.zeros(N_tr, dtype=np.float32)
    oof_cs_lgb = np.zeros(N_tr, dtype=np.float32)

    cand_nc_net = np.zeros(N_cand, dtype=np.float32)
    cand_nc_prob = np.zeros(N_cand, dtype=np.float32)
    cand_nc_cf = np.zeros(N_cand, dtype=np.float32)
    cand_nc_svr = np.zeros(N_cand, dtype=np.float32)
    cand_nc_et = np.zeros(N_cand, dtype=np.float32)
    cand_nc_lgb = np.zeros(N_cand, dtype=np.float32)
    cand_nc_lgb_prob = np.zeros(N_cand, dtype=np.float32)

    cand_cs_net = np.zeros(N_cand, dtype=np.float32)
    cand_cs_prob = np.zeros(N_cand, dtype=np.float32)
    cand_cs_svr = np.zeros(N_cand, dtype=np.float32)
    cand_cs_et = np.zeros(N_cand, dtype=np.float32)
    cand_cs_lgb = np.zeros(N_cand, dtype=np.float32)

    # Regime A (Full Circle + 32M CF + Neural) & Regime B (Circle + Content, Zero ML CF)
    oof_fc_net = np.zeros(N_tr, dtype=np.float32)
    oof_fc_prob = np.zeros(N_tr, dtype=np.float32)
    oof_fc_cf = np.zeros(N_tr, dtype=np.float32)
    oof_fc_svr = np.zeros(N_tr, dtype=np.float32)
    oof_fc_et = np.zeros(N_tr, dtype=np.float32)
    oof_fc_lgb = np.zeros(N_tr, dtype=np.float32)
    oof_fc_lgb_prob = np.zeros(N_tr, dtype=np.float32)

    oof_cn_net = np.zeros(N_tr, dtype=np.float32)
    oof_cn_prob = np.zeros(N_tr, dtype=np.float32)
    oof_cn_svr = np.zeros(N_tr, dtype=np.float32)
    oof_cn_et = np.zeros(N_tr, dtype=np.float32)
    oof_cn_lgb = np.zeros(N_tr, dtype=np.float32)
    oof_cn_lgb_prob = np.zeros(N_tr, dtype=np.float32)

    oof_c_cov = np.zeros(N_tr, dtype=np.float32)
    oof_circle_only = np.zeros(N_tr, dtype=np.float32)

    cand_fc_net = np.zeros(N_cand, dtype=np.float32)
    cand_fc_prob = np.zeros(N_cand, dtype=np.float32)
    cand_fc_cf = np.zeros(N_cand, dtype=np.float32)
    cand_fc_svr = np.zeros(N_cand, dtype=np.float32)
    cand_fc_et = np.zeros(N_cand, dtype=np.float32)
    cand_fc_lgb = np.zeros(N_cand, dtype=np.float32)
    cand_fc_lgb_prob = np.zeros(N_cand, dtype=np.float32)

    cand_cn_net = np.zeros(N_cand, dtype=np.float32)
    cand_cn_prob = np.zeros(N_cand, dtype=np.float32)
    cand_cn_svr = np.zeros(N_cand, dtype=np.float32)
    cand_cn_et = np.zeros(N_cand, dtype=np.float32)
    cand_cn_lgb = np.zeros(N_cand, dtype=np.float32)
    cand_cn_lgb_prob = np.zeros(N_cand, dtype=np.float32)

    svd_pca = PCA(n_components=12, random_state=42).fit(active_svd[np.linalg.norm(active_svd, axis=1) > 0.01])
    gen_pca = PCA(n_components=16, random_state=42).fit(active_gen[np.linalg.norm(active_gen, axis=1) > 0.01])
    tr_ml_ids_all = tr_df["ml32Id"].to_numpy(dtype=np.int32)
    cand_tz_full = cand_df["twin_z"].to_numpy(dtype=np.float32)
    cand_tl_full = cand_df["twin_love_shrunk"].to_numpy(dtype=np.float32)
    cand_tc_full = cand_df["twin_count"].to_numpy(dtype=np.float32)

    print("\n[cv] Running 5-fold stratified CV on TRUE ratings (zero year feature, zero leakage)...", flush=True)
    t_cv = time.time()
    for fold, (tr_i, va_i) in enumerate(skf.split(tr_df, strata)):
        f_tr_y = y_raw[tr_i]
        f_tr_h = y_high[tr_i]
        # Decade-residualized values ONLY for entity target encoding (so directors/countries don't pick up era bias!)
        f_tr_decs = tr_decades[tr_i]
        f_gmean = float(f_tr_y.mean())
        f_dmean = {d: (float(f_tr_y[f_tr_decs == d].mean()) if (f_tr_decs == d).sum() >= 5 else f_gmean) for d in dec_raw_means}
        f_tr_resid = f_tr_y - np.array([f_dmean[d] for d in f_tr_decs], dtype=np.float32)

        # Leak-free fold MovieLens Taste-Twins
        tz_tr, tl_tr, tc_tr = compute_fold_twin_features(cf, tr_ml_ids_all[tr_i], f_tr_y, tr_ml_ids_all[tr_i])
        tz_va, tl_va, tc_va = compute_fold_twin_features(cf, tr_ml_ids_all[tr_i], f_tr_y, tr_ml_ids_all[va_i])

        va_parsed = {k: [v[i] for i in va_i] for k, v in tr_parsed.items()}
        tr_parsed_f = {k: [v[i] for i in tr_i] for k, v in tr_parsed.items()}

        X_sem_tr, X_cf_tr_raw, X_meta_tr = build_fold_blocks(
            tr_i, f_tr_y, f_tr_resid, tr_parsed, tr_bge, tr_svd, tr_gen, tr_static, tr_df,
            tr_parsed_f, tr_bge[tr_i], tr_svd[tr_i], tr_gen[tr_i], tr_static[tr_i], tr_df.iloc[tr_i],
            tz_tr, tl_tr, tc_tr, proto_embs, svd_pca, gen_pca, is_train_self=True,
        )
        X_sem_va, X_cf_va_raw, X_meta_va = build_fold_blocks(
            tr_i, f_tr_y, f_tr_resid, tr_parsed, tr_bge, tr_svd, tr_gen, tr_static, tr_df,
            va_parsed, tr_bge[va_i], tr_svd[va_i], tr_gen[va_i], tr_static[va_i], tr_df.iloc[va_i],
            tz_va, tl_va, tc_va, proto_embs, svd_pca, gen_pca, is_train_self=False,
        )
        X_sem_ca, X_cf_ca_raw, X_meta_ca = build_fold_blocks(
            tr_i, f_tr_y, f_tr_resid, tr_parsed, tr_bge, tr_svd, tr_gen, tr_static, tr_df,
            cand_parsed, cand_bge, cand_svd, cand_gen, cand_static, cand_df,
            cand_tz_full, cand_tl_full, cand_tc_full, proto_embs, svd_pca, gen_pca, is_train_self=False,
        )

        # Leak-free inner-OOF modality experts (BGE-384, Clean Genome-982, SVD-64)
        inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=77 + fold)
        inner_bins = (f_tr_y >= 3.5).astype(int)

        def fit_oof_expert(X_m_tr, X_m_va, X_m_ca, alphas, mask_tr=None, mask_va=None, mask_ca=None):
            if mask_tr is None:
                mask_tr = np.ones(len(tr_i), dtype=bool)
            if mask_va is None:
                mask_va = np.ones(len(va_i), dtype=bool)
            if mask_ca is None:
                mask_ca = np.ones(N_cand, dtype=bool)
            full_m = RidgeCV(alphas=alphas).fit(X_m_tr[mask_tr], f_tr_y[mask_tr])
            va_p = np.where(mask_va, full_m.predict(X_m_va), f_gmean).astype(np.float32)
            ca_p = np.where(mask_ca, full_m.predict(X_m_ca), f_gmean).astype(np.float32)
            tr_p = np.full(len(tr_i), f_gmean, dtype=np.float32)
            for itr, iva in inner_skf.split(tr_i, inner_bins):
                mt, mv = mask_tr[itr], mask_tr[iva]
                if mt.sum() >= 20 and mv.sum() > 0:
                    m_in = RidgeCV(alphas=alphas).fit(X_m_tr[itr][mt], f_tr_y[itr][mt])
                    tr_p[iva[mv]] = m_in.predict(X_m_tr[iva][mv]).astype(np.float32)
            return tr_p, va_p, ca_p

        has_g_tr = np.linalg.norm(tr_gen[tr_i], axis=1) > 0.01
        has_g_va = np.linalg.norm(tr_gen[va_i], axis=1) > 0.01
        has_g_ca = np.linalg.norm(cand_gen, axis=1) > 0.01
        has_s_tr = np.linalg.norm(tr_svd[tr_i], axis=1) > 0.01
        has_s_va = np.linalg.norm(tr_svd[va_i], axis=1) > 0.01
        has_s_ca = np.linalg.norm(cand_svd, axis=1) > 0.01

        b_tr_pred, b_va_pred, b_ca_pred = fit_oof_expert(
            X_sem_tr, X_sem_va, X_sem_ca, np.logspace(-0.5, 2.5, 12)
        )
        g_tr_pred, g_va_pred, g_ca_pred = fit_oof_expert(
            tr_gen[tr_i], tr_gen[va_i], cand_gen, np.logspace(0.5, 3.5, 12), has_g_tr, has_g_va, has_g_ca
        )
        s_tr_pred, s_va_pred, s_ca_pred = fit_oof_expert(
            tr_svd[tr_i], tr_svd[va_i], cand_svd, np.logspace(0.0, 3.0, 12), has_s_tr, has_s_va, has_s_ca
        )

        # Pure high-SNR MovieLens CF block (17 cols)
        X_cf_pure_tr = np.column_stack([X_cf_tr_raw[:, :15], s_tr_pred, g_tr_pred]).astype(np.float32)
        X_cf_pure_va = np.column_stack([X_cf_va_raw[:, :15], s_va_pred, g_va_pred]).astype(np.float32)
        X_cf_pure_ca = np.column_stack([X_cf_ca_raw[:, :15], s_ca_pred, g_ca_pred]).astype(np.float32)

        # Distilled Meta + BGE-OOF block (56 cols)
        X_meta_bge_tr = np.column_stack([X_meta_tr, b_tr_pred]).astype(np.float32)
        X_meta_bge_va = np.column_stack([X_meta_va, b_va_pred]).astype(np.float32)
        X_meta_bge_ca = np.column_stack([X_meta_ca, b_ca_pred]).astype(np.float32)

        sc_cf = StandardScaler().fit(X_cf_pure_tr)
        sc_meta = StandardScaler().fit(X_meta_bge_tr)
        X_cf_tr_s, X_cf_va_s, X_cf_ca_s = sc_cf.transform(X_cf_pure_tr), sc_cf.transform(X_cf_pure_va), sc_cf.transform(X_cf_pure_ca)
        X_meta_tr_s, X_meta_va_s, X_meta_ca_s = sc_meta.transform(X_meta_bge_tr), sc_meta.transform(X_meta_bge_va), sc_meta.transform(X_meta_bge_ca)

        def unit_block(A_tr, A_va, A_ca, w):
            sc = StandardScaler().fit(A_tr)
            s = w / math.sqrt(A_tr.shape[1])
            return sc.transform(A_tr) * s, sc.transform(A_va) * s, sc.transform(A_ca) * s

        b0_tr, b0_va, b0_ca = unit_block(
            X_cf_pure_tr[:, [0, 1, 2, 3, 15, 16]], X_cf_pure_va[:, [0, 1, 2, 3, 15, 16]], X_cf_pure_ca[:, [0, 1, 2, 3, 15, 16]], 2.8
        )
        b1_tr, b1_va, b1_ca = unit_block(X_cf_pure_tr, X_cf_pure_va, X_cf_pure_ca, 1.4)
        b2_tr, b2_va, b2_ca = unit_block(X_meta_bge_tr, X_meta_bge_va, X_meta_bge_ca, 1.6)
        b3_tr, b3_va, b3_ca = X_sem_tr * 1.1, X_sem_va * 1.1, X_sem_ca * 1.1
        b4_tr, b4_va, b4_ca = tr_svd[tr_i] * 0.8, tr_svd[va_i] * 0.8, cand_svd * 0.8

        # ======================================================================
        # REGIME C1: Exact v5 No-Circle Full-CF Specialists (fallback when circle=0)
        # ======================================================================
        va_nr, va_np, ca_nr, ca_np = train_cinephile_net_ensemble(
            X_sem_tr, X_cf_tr_s, X_meta_tr_s, f_tr_y, f_tr_h,
            X_sem_va, X_cf_va_s, X_meta_va_s,
            X_sem_ca, X_cf_ca_s, X_meta_ca_s,
            cf_enabled=True, n_seeds=3 if has_circle_data else 4, epochs=65 if has_circle_data else 70,
        )
        oof_nc_net[va_i] = va_nr
        oof_nc_prob[va_i] = va_np
        cand_nc_net += ca_nr / 5.0
        cand_nc_prob += ca_np / 5.0

        nc_cf_reg = RidgeCV(alphas=np.logspace(0.0, 3.5, 20)).fit(X_cf_tr_s, f_tr_y)
        oof_nc_cf[va_i] = nc_cf_reg.predict(X_cf_va_s).astype(np.float32)
        cand_nc_cf += nc_cf_reg.predict(X_cf_ca_s).astype(np.float32) / 5.0

        X_svr_nc_tr = np.hstack([b0_tr, b1_tr, b2_tr, b3_tr, b4_tr])
        X_svr_nc_va = np.hstack([b0_va, b1_va, b2_va, b3_va, b4_va])
        X_svr_nc_ca = np.hstack([b0_ca, b1_ca, b2_ca, b3_ca, b4_ca])
        nc_svr = SVR(kernel="rbf", C=1.5, epsilon=0.12, gamma="scale").fit(X_svr_nc_tr, f_tr_y)
        oof_nc_svr[va_i] = nc_svr.predict(X_svr_nc_va).astype(np.float32)
        cand_nc_svr += nc_svr.predict(X_svr_nc_ca).astype(np.float32) / 5.0

        X_dense_nc_tr = np.column_stack([X_cf_pure_tr, X_meta_bge_tr])
        X_dense_nc_va = np.column_stack([X_cf_pure_va, X_meta_bge_va])
        X_dense_nc_ca = np.column_stack([X_cf_pure_ca, X_meta_bge_ca])
        nc_et = ExtraTreesRegressor(
            n_estimators=350, max_depth=9, min_samples_leaf=7, max_features=0.45,
            random_state=42 + fold, n_jobs=-1,
        ).fit(X_dense_nc_tr, f_tr_y)
        oof_nc_et[va_i] = nc_et.predict(X_dense_nc_va).astype(np.float32)
        cand_nc_et += nc_et.predict(X_dense_nc_ca).astype(np.float32) / 5.0

        nc_lgb = lgb.LGBMRegressor(
            n_estimators=220, learning_rate=0.025, num_leaves=8, max_depth=3,
            min_child_samples=22, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
            reg_alpha=1.5, reg_lambda=15.0, random_state=42 + fold, n_jobs=-1, verbose=-1,
        ).fit(X_dense_nc_tr, f_tr_y)
        oof_nc_lgb[va_i] = nc_lgb.predict(X_dense_nc_va).astype(np.float32)
        cand_nc_lgb += nc_lgb.predict(X_dense_nc_ca).astype(np.float32) / 5.0

        nc_lgb_clf = lgb.LGBMClassifier(
            n_estimators=180, learning_rate=0.025, num_leaves=8, max_depth=3,
            min_child_samples=25, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
            reg_alpha=1.5, reg_lambda=15.0, class_weight="balanced", random_state=142 + fold, n_jobs=-1, verbose=-1,
        ).fit(X_dense_nc_tr, f_tr_h.astype(int))
        oof_nc_lgb_prob[va_i] = nc_lgb_clf.predict_proba(X_dense_nc_va)[:, 1].astype(np.float32)
        cand_nc_lgb_prob += nc_lgb_clf.predict_proba(X_dense_nc_ca)[:, 1].astype(np.float32) / 5.0

        # ======================================================================
        # REGIME C2: Exact v5 Cold-Start Specialists (ZERO Circle & ZERO ML CF!)
        # ======================================================================
        va_cs_r, va_cs_p, ca_cs_r, ca_cs_p = train_cinephile_net_ensemble(
            X_sem_tr, np.zeros((len(tr_i), 1), dtype=np.float32), X_meta_tr_s, f_tr_y, f_tr_h,
            X_sem_va, np.zeros((len(va_i), 1), dtype=np.float32), X_meta_va_s,
            X_sem_ca, np.zeros((N_cand, 1), dtype=np.float32), X_meta_ca_s,
            cf_enabled=False, n_seeds=3 if has_circle_data else 4, epochs=65 if has_circle_data else 70,
        )
        oof_cs_net[va_i] = va_cs_r
        oof_cs_prob[va_i] = va_cs_p
        cand_cs_net += ca_cs_r / 5.0
        cand_cs_prob += ca_cs_p / 5.0

        cs_svr = SVR(kernel="rbf", C=1.5, epsilon=0.12, gamma="scale").fit(np.hstack([b2_tr, b3_tr]), f_tr_y)
        oof_cs_svr[va_i] = cs_svr.predict(np.hstack([b2_va, b3_va])).astype(np.float32)
        cand_cs_svr += cs_svr.predict(np.hstack([b2_ca, b3_ca])).astype(np.float32) / 5.0

        cs_et = ExtraTreesRegressor(
            n_estimators=350, max_depth=9, min_samples_leaf=7, max_features=0.45,
            random_state=242 + fold, n_jobs=-1,
        ).fit(X_meta_bge_tr, f_tr_y)
        oof_cs_et[va_i] = cs_et.predict(X_meta_bge_va).astype(np.float32)
        cand_cs_et += cs_et.predict(X_meta_bge_ca).astype(np.float32) / 5.0

        cs_lgb = lgb.LGBMRegressor(
            n_estimators=200, learning_rate=0.025, num_leaves=8, max_depth=3,
            min_child_samples=22, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
            reg_alpha=1.5, reg_lambda=15.0, random_state=342 + fold, n_jobs=-1, verbose=-1,
        ).fit(X_meta_bge_tr, f_tr_y)
        oof_cs_lgb[va_i] = cs_lgb.predict(X_meta_bge_va).astype(np.float32)
        cand_cs_lgb += cs_lgb.predict(X_meta_bge_ca).astype(np.float32) / 5.0

        # ======================================================================
        # REGIMES A & B: Letterboxd Circle + Neural (+32M CF / Zero-CF Modern!)
        # ======================================================================
        if has_circle_data:
            tr_tcs_f = [tr_tconsts_all[i] for i in tr_i]
            va_tcs_f = [tr_tconsts_all[i] for i in va_i]
            C_tr, _ = compute_fold_circle_features(circle, tr_tcs_f, f_tr_y, tr_tcs_f, is_train_self=True, fold_seed=200 + fold)
            C_va, cov_va = compute_fold_circle_features(circle, tr_tcs_f, f_tr_y, va_tcs_f, is_train_self=False)
            C_ca, _ = compute_fold_circle_features(circle, tr_tcs_f, f_tr_y, cand_tconsts_all, is_train_self=False)
            oof_c_cov[va_i] = cov_va

            sc_circ = StandardScaler().fit(C_tr)
            C_tr_s, C_va_s, C_ca_s = sc_circ.transform(C_tr), sc_circ.transform(C_va), sc_circ.transform(C_ca)
            circ_only_reg = RidgeCV(alphas=np.logspace(0.0, 3.0, 16)).fit(C_tr_s, f_tr_y)
            oof_circle_only[va_i] = circ_only_reg.predict(C_va_s).astype(np.float32)

            # Combined Circle (10) + MovieLens CF (17) collaborative tower (27 cols)
            X_cc_tr = np.column_stack([C_tr, X_cf_pure_tr]).astype(np.float32)
            X_cc_va = np.column_stack([C_va, X_cf_pure_va]).astype(np.float32)
            X_cc_ca = np.column_stack([C_ca, X_cf_pure_ca]).astype(np.float32)
            sc_cc = StandardScaler().fit(X_cc_tr)
            X_cc_tr_s, X_cc_va_s, X_cc_ca_s = sc_cc.transform(X_cc_tr), sc_cc.transform(X_cc_va), sc_cc.transform(X_cc_ca)

            # --- Regime A1: CinephileNet (BGE-384 + Letterboxd Circle + 32M CF + Meta) ---
            va_fcr, va_fcp, ca_fcr, ca_fcp = train_cinephile_net_ensemble(
                X_sem_tr, X_cc_tr_s, X_meta_tr_s, f_tr_y, f_tr_h,
                X_sem_va, X_cc_va_s, X_meta_va_s,
                X_sem_ca, X_cc_ca_s, X_meta_ca_s,
                cf_enabled=True, n_seeds=4, epochs=70,
            )
            oof_fc_net[va_i] = va_fcr
            oof_fc_prob[va_i] = va_fcp
            cand_fc_net += ca_fcr / 5.0
            cand_fc_prob += ca_fcp / 5.0

            # --- Regime A2: Collaborative Ridge (Letterboxd Circle + 32M EASE^R/SVD/Twins) ---
            fc_cf_reg = RidgeCV(alphas=np.logspace(0.0, 3.5, 20)).fit(X_cc_tr_s, f_tr_y)
            oof_fc_cf[va_i] = fc_cf_reg.predict(X_cc_va_s).astype(np.float32)
            cand_fc_cf += fc_cf_reg.predict(X_cc_ca_s).astype(np.float32) / 5.0

            # --- Regime A3: Multi-Modal RBF-SVR (Energy-Balanced Circle + CF + Meta + BGE + SVD) ---
            bc0_tr, bc0_va, bc0_ca = unit_block(C_tr[:, [0, 1, 2, 3, 4, 9]], C_va[:, [0, 1, 2, 3, 4, 9]], C_ca[:, [0, 1, 2, 3, 4, 9]], 3.6)
            bc1_tr, bc1_va, bc1_ca = unit_block(C_tr, C_va, C_ca, 1.6)
            X_svr_fc_tr = np.hstack([bc0_tr, bc1_tr, b0_tr * 0.85, b1_tr * 0.85, b2_tr * 0.9, b3_tr * 0.8, b4_tr * 0.7])
            X_svr_fc_va = np.hstack([bc0_va, bc1_va, b0_va * 0.85, b1_va * 0.85, b2_va * 0.9, b3_va * 0.8, b4_va * 0.7])
            X_svr_fc_ca = np.hstack([bc0_ca, bc1_ca, b0_ca * 0.85, b1_ca * 0.85, b2_ca * 0.9, b3_ca * 0.8, b4_ca * 0.7])
            fc_svr = SVR(kernel="rbf", C=1.6, epsilon=0.10, gamma="scale").fit(X_svr_fc_tr, f_tr_y)
            oof_fc_svr[va_i] = fc_svr.predict(X_svr_fc_va).astype(np.float32)
            cand_fc_svr += fc_svr.predict(X_svr_fc_ca).astype(np.float32) / 5.0

            # --- Regime A4 & A5: ExtraTrees + LightGBM on 83 Distilled Signals ---
            X_dense_fc_tr = np.column_stack([C_tr, X_cf_pure_tr, X_meta_bge_tr])
            X_dense_fc_va = np.column_stack([C_va, X_cf_pure_va, X_meta_bge_va])
            X_dense_fc_ca = np.column_stack([C_ca, X_cf_pure_ca, X_meta_bge_ca])
            fc_et = ExtraTreesRegressor(
                n_estimators=400, max_depth=9, min_samples_leaf=6, max_features=0.45,
                random_state=442 + fold, n_jobs=-1,
            ).fit(X_dense_fc_tr, f_tr_y)
            oof_fc_et[va_i] = fc_et.predict(X_dense_fc_va).astype(np.float32)
            cand_fc_et += fc_et.predict(X_dense_fc_ca).astype(np.float32) / 5.0

            fc_lgb = lgb.LGBMRegressor(
                n_estimators=220, learning_rate=0.025, num_leaves=8, max_depth=3,
                min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                reg_alpha=1.2, reg_lambda=12.0, random_state=442 + fold, n_jobs=-1, verbose=-1,
            ).fit(X_dense_fc_tr, f_tr_y)
            oof_fc_lgb[va_i] = fc_lgb.predict(X_dense_fc_va).astype(np.float32)
            cand_fc_lgb += fc_lgb.predict(X_dense_fc_ca).astype(np.float32) / 5.0

            fc_lgb_clf = lgb.LGBMClassifier(
                n_estimators=180, learning_rate=0.025, num_leaves=8, max_depth=3,
                min_child_samples=22, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                reg_alpha=1.2, reg_lambda=12.0, class_weight="balanced", random_state=542 + fold, n_jobs=-1, verbose=-1,
            ).fit(X_dense_fc_tr, f_tr_h.astype(int))
            oof_fc_lgb_prob[va_i] = fc_lgb_clf.predict_proba(X_dense_fc_va)[:, 1].astype(np.float32)
            cand_fc_lgb_prob += fc_lgb_clf.predict_proba(X_dense_fc_ca)[:, 1].astype(np.float32) / 5.0

            # --- Regime B: Circle + Content/Neural (ZERO MovieLens CF — for 2024–2026!) ---
            va_cnr, va_cnp, ca_cnr, ca_cnp = train_cinephile_net_ensemble(
                X_sem_tr, C_tr_s, X_meta_tr_s, f_tr_y, f_tr_h,
                X_sem_va, C_va_s, X_meta_va_s,
                X_sem_ca, C_ca_s, X_meta_ca_s,
                cf_enabled=True, n_seeds=4, epochs=70,
            )
            oof_cn_net[va_i] = va_cnr
            oof_cn_prob[va_i] = va_cnp
            cand_cn_net += ca_cnr / 5.0
            cand_cn_prob += ca_cnp / 5.0

            X_svr_cn_tr = np.hstack([bc0_tr, bc1_tr, b2_tr, b3_tr])
            X_svr_cn_va = np.hstack([bc0_va, bc1_va, b2_va, b3_va])
            X_svr_cn_ca = np.hstack([bc0_ca, bc1_ca, b2_ca, b3_ca])
            cn_svr = SVR(kernel="rbf", C=1.6, epsilon=0.10, gamma="scale").fit(X_svr_cn_tr, f_tr_y)
            oof_cn_svr[va_i] = cn_svr.predict(X_svr_cn_va).astype(np.float32)
            cand_cn_svr += cn_svr.predict(X_svr_cn_ca).astype(np.float32) / 5.0

            X_dense_cn_tr = np.column_stack([C_tr, X_meta_bge_tr])
            X_dense_cn_va = np.column_stack([C_va, X_meta_bge_va])
            X_dense_cn_ca = np.column_stack([C_ca, X_meta_bge_ca])
            cn_et = ExtraTreesRegressor(
                n_estimators=400, max_depth=9, min_samples_leaf=6, max_features=0.45,
                random_state=642 + fold, n_jobs=-1,
            ).fit(X_dense_cn_tr, f_tr_y)
            oof_cn_et[va_i] = cn_et.predict(X_dense_cn_va).astype(np.float32)
            cand_cn_et += cn_et.predict(X_dense_cn_ca).astype(np.float32) / 5.0

            cn_lgb = lgb.LGBMRegressor(
                n_estimators=220, learning_rate=0.025, num_leaves=8, max_depth=3,
                min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                reg_alpha=1.2, reg_lambda=12.0, random_state=642 + fold, n_jobs=-1, verbose=-1,
            ).fit(X_dense_cn_tr, f_tr_y)
            oof_cn_lgb[va_i] = cn_lgb.predict(X_dense_cn_va).astype(np.float32)
            cand_cn_lgb += cn_lgb.predict(X_dense_cn_ca).astype(np.float32) / 5.0

            cn_lgb_clf = lgb.LGBMClassifier(
                n_estimators=180, learning_rate=0.025, num_leaves=8, max_depth=3,
                min_child_samples=22, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                reg_alpha=1.2, reg_lambda=12.0, class_weight="balanced", random_state=742 + fold, n_jobs=-1, verbose=-1,
            ).fit(X_dense_cn_tr, f_tr_h.astype(int))
            oof_cn_lgb_prob[va_i] = cn_lgb_clf.predict_proba(X_dense_cn_va)[:, 1].astype(np.float32)
            cand_cn_lgb_prob += cn_lgb_clf.predict_proba(X_dense_cn_ca)[:, 1].astype(np.float32) / 5.0

        print(f"  Fold {fold+1}/5 done ({time.time()-t_cv:.1f}s elapsed)", flush=True)

    # ==========================================================================
    # Evaluate All Models & Fit Calibrated 3-Regime Availability-Aware Stacker
    # ==========================================================================
    print("\n=== 5-FOLD OUT-OF-FOLD CV RESULTS (TRUE RAW RATINGS, ZERO YEAR FEATURE!) ===", flush=True)
    evaluate_preds(y_raw, oof_nc_net, tr_years, "v5-1. CinephileNet (NoCirc)")
    evaluate_preds(y_raw, oof_nc_cf, tr_years, "v5-2. EASE^R+SVD+Gen+Twins")
    evaluate_preds(y_raw, oof_nc_svr, tr_years, "v5-3. Multi-Modal RBF-SVR")
    evaluate_preds(y_raw, oof_nc_et, tr_years, "v5-4. ExtraTrees (NoCirc)")
    evaluate_preds(y_raw, oof_nc_lgb, tr_years, "v5-5. LightGBM (NoCirc)")
    evaluate_preds(y_raw, oof_cs_net, tr_years, "CS1. Cold-Start NeuralNet")
    evaluate_preds(y_raw, oof_cs_svr, tr_years, "CS2. Cold-Start RBF-SVR")
    evaluate_preds(y_raw, oof_cs_et, tr_years, "CS3. Cold-Start ExtraTrees")
    evaluate_preds(y_raw, oof_cs_lgb, tr_years, "CS4. Cold-Start LightGBM")

    OOF_nc = np.column_stack([oof_nc_net, oof_nc_cf, oof_nc_svr, oof_nc_et, oof_nc_lgb])
    w_nc = fit_simplex_stacker(OOF_nc, y_raw, l2=0.008)
    oof_ens_nc = OOF_nc @ w_nc

    OOF_cs = np.column_stack([oof_cs_net, oof_cs_svr, oof_cs_et, oof_cs_lgb])
    w_cs = fit_simplex_stacker(OOF_cs, y_raw, l2=0.008)
    oof_ens_cs_raw = OOF_cs @ w_cs

    tr_cf_cov = np.clip(tr_df["ml_count"].to_numpy(dtype=np.float32) / 40.0, 0.0, 1.0)
    nc_mu, nc_sd = float(oof_ens_nc.mean()), float(max(oof_ens_nc.std(), 0.2))
    cs_mu, cs_sd = float(oof_ens_cs_raw.mean()), float(max(oof_ens_cs_raw.std(), 0.2))
    oof_ens_cs_v5 = nc_mu + (oof_ens_cs_raw - cs_mu) * (nc_sd * 0.94 / cs_sd)
    oof_v5_avail = tr_cf_cov * oof_ens_nc + (1.0 - tr_cf_cov) * oof_ens_cs_v5

    if has_circle_data:
        print("\n--- v6 Letterboxd Circle + Neural Models (Strict Zero-Leakage 5-Fold CV) ---", flush=True)
        evaluate_preds(y_raw, oof_circle_only, tr_years, "C0. Pure Circle Ridge (10f)")
        evaluate_preds(y_raw, oof_fc_net, tr_years, "A1. CinephileNet (Circ+CF)")
        evaluate_preds(y_raw, oof_fc_cf, tr_years, "A2. Circle+EASE^R CF Ridge")
        evaluate_preds(y_raw, oof_fc_svr, tr_years, "A3. Multi-Modal SVR (Circ)")
        evaluate_preds(y_raw, oof_fc_et, tr_years, "A4. ExtraTrees (Circ+CF)")
        evaluate_preds(y_raw, oof_fc_lgb, tr_years, "A5. LightGBM (Circ+CF)")
        evaluate_preds(y_raw, oof_cn_net, tr_years, "B1. Circle+Neural (No-CF)")
        evaluate_preds(y_raw, oof_cn_svr, tr_years, "B2. Circle+SVR (No-CF)")
        evaluate_preds(y_raw, oof_cn_et, tr_years, "B3. Circle+ET (No-CF)")
        evaluate_preds(y_raw, oof_cn_lgb, tr_years, "B4. Circle+LGB (No-CF)")

        OOF_fc = np.column_stack([oof_fc_net, oof_fc_cf, oof_fc_svr, oof_fc_et, oof_fc_lgb])
        w_full = fit_simplex_stacker(OOF_fc, y_raw, l2=0.008)
        oof_ens_full = OOF_fc @ w_full

        OOF_cn = np.column_stack([oof_cn_net, oof_cn_svr, oof_cn_et, oof_cn_lgb])
        w_cn = fit_simplex_stacker(OOF_cn, y_raw, l2=0.008)
        oof_ens_cn_raw = OOF_cn @ w_cn

        fl_mu, fl_sd = float(oof_ens_full.mean()), float(max(oof_ens_full.std(), 0.2))
        cn_mu, cn_sd = float(oof_ens_cn_raw.mean()), float(max(oof_ens_cn_raw.std(), 0.2))
        oof_ens_cn = fl_mu + (oof_ens_cn_raw - cn_mu) * (fl_sd * 0.98 / cn_sd)
        oof_ens_nc_al = fl_mu + (oof_ens_nc - nc_mu) * (fl_sd * 0.92 / nc_sd)
        oof_ens_cs_al = fl_mu + (oof_ens_cs_raw - cs_mu) * (fl_sd * 0.86 / cs_sd)

        oof_with_c = tr_cf_cov * oof_ens_full + (1.0 - tr_cf_cov) * oof_ens_cn
        oof_no_c = tr_cf_cov * oof_ens_nc_al + (1.0 - tr_cf_cov) * oof_ens_cs_al
        oof_final = oof_c_cov * oof_with_c + (1.0 - oof_c_cov) * oof_no_c

        oof_mp_with_c = tr_cf_cov * (0.50 * oof_fc_prob + 0.50 * oof_fc_lgb_prob) + (1.0 - tr_cf_cov) * (0.50 * oof_cn_prob + 0.50 * oof_cn_lgb_prob)
        oof_mp_no_c = tr_cf_cov * (0.50 * oof_nc_prob + 0.50 * oof_nc_lgb_prob) + (1.0 - tr_cf_cov) * oof_cs_prob
        oof_mp_prob = oof_c_cov * oof_mp_with_c + (1.0 - oof_c_cov) * oof_mp_no_c
        oof_hybrid = oof_final + 0.16 * (oof_mp_prob - float(oof_mp_prob.mean()))
    else:
        w_full = w_nc
        w_cn = w_cs
        fl_mu, fl_sd = nc_mu, nc_sd
        cn_mu, cn_sd = cs_mu, cs_sd
        oof_ens_full = oof_ens_nc
        oof_final = oof_v5_avail
        oof_mp_prob = tr_cf_cov * (0.50 * oof_nc_prob + 0.50 * oof_nc_lgb_prob) + (1.0 - tr_cf_cov) * oof_cs_prob
        oof_hybrid = oof_final + 0.18 * (oof_mp_prob - float(oof_mp_prob.mean()))

    print("\n=== ENSEMBLE STACKING RESULTS (ZERO YEAR FEATURE!) ===", flush=True)
    m_v5_base = evaluate_preds(y_raw, oof_v5_avail, tr_years, "v5 Baseline (No-Circle)")
    if has_circle_data:
        print(
            f"  v6 Full-Circle weights:  CinephileNet={w_full[0]:.4f}, CircleCF={w_full[1]:.4f}, "
            f"RBF_SVR={w_full[2]:.4f}, ExtraTrees={w_full[3]:.4f}, LightGBM={w_full[4]:.4f}"
        )
        print(
            f"  v6 Circle-NoCF weights:  CN_NeuralNet={w_cn[0]:.4f}, CN_SVR={w_cn[1]:.4f}, "
            f"CN_ExtraTrees={w_cn[2]:.4f}, CN_LightGBM={w_cn[3]:.4f}"
        )
        evaluate_preds(y_raw, oof_ens_full, tr_years, "v6 Full Circle+CF+Neural")
        evaluate_preds(y_raw, oof_ens_cn, tr_years, "v6 Circle+Neural (No-CF)")
    print(
        f"  No-Circle CF weights:    NC_NeuralNet={w_nc[0]:.4f}, NC_CF={w_nc[1]:.4f}, "
        f"NC_SVR={w_nc[2]:.4f}, NC_ET={w_nc[3]:.4f}, NC_LGB={w_nc[4]:.4f}"
    )
    print(
        f"  Cold-Start weights:      CS_NeuralNet={w_cs[0]:.4f}, CS_SVR={w_cs[1]:.4f}, "
        f"CS_ExtraTrees={w_cs[2]:.4f}, CS_LightGBM={w_cs[3]:.4f}"
    )
    m_final = evaluate_preds(y_raw, oof_final, tr_years, "v6 Availability-Aware" if has_circle_data else "v5 Availability-Aware")
    m_hybrid = evaluate_preds(y_raw, oof_hybrid, tr_years, "v6 Hybrid (+Masterpiece)" if has_circle_data else "v5 Hybrid (+Masterpiece)")
    m_rep = m_final if m_final["pearson"] >= m_hybrid["pearson"] else m_hybrid

    # ==========================================================================
    # Score All Candidates with 3-Regime Coverage-Aware Alignment & Circle Display
    # ==========================================================================
    cand_circle_disp = compute_full_circle_display(circle, tr_tconsts_all, y_raw, cand_tconsts_all)
    cand_cf_cov = np.clip(cand_df["ml_count"].to_numpy(dtype=np.float32) / 40.0, 0.0, 1.0)
    cand_c_cov = cand_circle_disp["cov"]

    cand_nc_pred = (
        w_nc[0] * cand_nc_net + w_nc[1] * cand_nc_cf + w_nc[2] * cand_nc_svr
        + w_nc[3] * cand_nc_et + w_nc[4] * cand_nc_lgb
    )
    cand_cs_raw = (
        w_cs[0] * cand_cs_net + w_cs[1] * cand_cs_svr + w_cs[2] * cand_cs_et + w_cs[3] * cand_cs_lgb
    )

    if has_circle_data:
        cand_fc_pred = (
            w_full[0] * cand_fc_net + w_full[1] * cand_fc_cf + w_full[2] * cand_fc_svr
            + w_full[3] * cand_fc_et + w_full[4] * cand_fc_lgb
        )
        cand_cn_raw = (
            w_cn[0] * cand_cn_net + w_cn[1] * cand_cn_svr + w_cn[2] * cand_cn_et + w_cn[3] * cand_cn_lgb
        )
        cand_cn_al = fl_mu + (cand_cn_raw - cn_mu) * (fl_sd * 0.98 / cn_sd)
        cand_nc_al = fl_mu + (cand_nc_pred - nc_mu) * (fl_sd * 0.92 / nc_sd)
        cand_cs_al = fl_mu + (cand_cs_raw - cs_mu) * (fl_sd * 0.86 / cs_sd)

        cand_with_c = cand_cf_cov * cand_fc_pred + (1.0 - cand_cf_cov) * cand_cn_al
        cand_no_c = cand_cf_cov * cand_nc_al + (1.0 - cand_cf_cov) * cand_cs_al
        cand_pred_base = cand_c_cov * cand_with_c + (1.0 - cand_c_cov) * cand_no_c

        cand_mp_with_c = cand_cf_cov * (0.50 * cand_fc_prob + 0.50 * cand_fc_lgb_prob) + (1.0 - cand_cf_cov) * (0.50 * cand_cn_prob + 0.50 * cand_cn_lgb_prob)
        cand_mp_no_c = cand_cf_cov * (0.50 * cand_nc_prob + 0.50 * cand_nc_lgb_prob) + (1.0 - cand_cf_cov) * cand_cs_prob
        cand_mp_prob = np.clip(cand_c_cov * cand_mp_with_c + (1.0 - cand_c_cov) * cand_mp_no_c, 0.0, 1.0)
    else:
        cand_cs_al = fl_mu + (cand_cs_raw - cs_mu) * (fl_sd * 0.94 / cs_sd)
        cand_pred_base = cand_cf_cov * cand_nc_pred + (1.0 - cand_cf_cov) * cand_cs_al
        cand_mp_prob = np.clip(
            cand_cf_cov * (0.50 * cand_nc_prob + 0.50 * cand_nc_lgb_prob)
            + (1.0 - cand_cf_cov) * cand_cs_prob,
            0.0, 1.0,
        )

    cand_df["circle_count"] = cand_circle_disp["count"]
    cand_df["circle_avg"] = np.round(cand_circle_disp["avg"], 2)
    cand_df["circle_love_pct"] = np.round(cand_circle_disp["love_pct"], 1)
    cand_df["circle_z_broad"] = cand_circle_disp["z_broad"]

    # Gentle uncertainty adjustment: pre-2023 movies with 0 ratings in 32M MovieLens AND <3 circle ratings get slight shrinkage
    cand_yr = cand_df["year"].to_numpy(dtype=np.int32)
    cand_mlc = cand_df["ml_count"].to_numpy(dtype=np.int32)
    cand_nv = cand_df["numVotes"].to_numpy(dtype=np.int32)
    cand_cc = cand_circle_disp["count"]
    obscure_pre23 = (cand_yr <= 2022) & (cand_mlc == 0) & (cand_cc < 3) & (cand_nv < 15000)
    obscurity_adj = np.where(obscure_pre23, -0.22, 0.0).astype(np.float32)

    # Penalty when MovieLens Taste-Twins OR Letterboxd Circle clearly dislike a film
    tw_cnt_c = cand_df["twin_count"].to_numpy(dtype=np.float32)
    tw_love_c = cand_df["twin_love_raw"].to_numpy(dtype=np.float32)
    twin_veto = np.where((tw_cnt_c >= 6) & (tw_love_c < 40.0), -0.45 * ((40.0 - tw_love_c) / 40.0), 0.0).astype(np.float32)
    cz_c = cand_circle_disp["z_broad"]
    circle_veto = np.where((cand_cc >= 4) & (cz_c < -0.55), -0.45 * np.minimum(1.0, (-0.55 - cz_c) / 0.80), 0.0).astype(np.float32)

    # Mild calibrated stretch on top tail so 4.0–4.8★ aligns with Reza's true masterpiece scale
    cand_pred_cal = fl_mu + (cand_pred_base - fl_mu) * 1.12 + 0.22 * (cand_mp_prob - 0.30) + obscurity_adj + twin_veto + circle_veto
    cand_pred_cal = np.clip(cand_pred_cal, 1.0, 4.92)

    cand_df["predRating"] = np.round(cand_pred_cal, 2)
    cand_df["masterpieceProb"] = np.round(cand_mp_prob, 3)
    cand_df["era7"] = cand_df["year"].apply(lambda y: era7_bucket(int(y)))
    cand_df["decade"] = cand_df["year"].apply(lambda y: decade_bucket(int(y)))
    cand_df["primary_director"] = cand_df["directors"].apply(lambda s: str(s or "").split(",")[0].strip())

    # Infer country fallback from original_language for 2024–2026 TMDB rows missing production_countries
    def resolve_country(pc: str, lang: str) -> str:
        c0 = str(pc or "").split(",")[0].strip()
        if c0:
            return c0
        return LANG_TO_COUNTRY.get(str(lang or "").strip().lower(), "")

    cand_df["primary_country"] = [
        resolve_country(pc, lg) for pc, lg in zip(cand_df["production_countries"].tolist(), cand_df["original_language"].tolist())
    ]

    # Zero-shot BGE tonal scores for high-precision moods
    cand_df["sim_arthouse"] = (cand_bge @ proto_embs["arthouse"]).astype(np.float32)
    cand_df["sim_thriller"] = (cand_bge @ proto_embs["thriller"]).astype(np.float32)
    cand_df["sim_light"] = (cand_bge @ proto_embs["light_warm"]).astype(np.float32)
    cand_df["sim_bleak"] = (cand_bge @ proto_embs["bleak_dark"]).astype(np.float32)

    # Full-train clean affinities for DNA & explanations (decade-residualized so DNA reflects pure craft!)
    full_resid = y_raw - np.array([dec_raw_means[d] for d in tr_decades], dtype=np.float32)
    dir_aff_full = fit_entity_aff_parsed(tr_parsed["directors"], full_resid, prior_m=2.0, min_count=2)
    gen_aff_full = fit_entity_aff_parsed(tr_parsed["genres"], full_resid, prior_m=8.0, min_count=5)
    ctry_aff_full = fit_entity_aff_parsed(tr_parsed["production_countries"], full_resid, prior_m=8.0, min_count=4)

    has_g_tr_all = np.linalg.norm(tr_gen, axis=1) > 0.01
    tag_corrs: dict[str, float] = {}
    if has_g_tr_all.sum() >= 50:
        tg_m = tr_gen[has_g_tr_all]
        ty_m = full_resid[has_g_tr_all]
        ty_c = ty_m - ty_m.mean()
        ty_n = np.linalg.norm(ty_c)
        for j, tname in enumerate(clean_genome_tags):
            col = tg_m[:, j]
            if col.std() < 0.04:
                continue
            cc = col - col.mean()
            tag_corrs[tname] = round(float((cc @ ty_c) / max(np.linalg.norm(cc) * ty_n, 1e-6)), 4)

    pos_tags = [t for t, v in sorted(tag_corrs.items(), key=lambda x: -x[1]) if v > 0.08][:12]
    neg_tags = [t for t, v in sorted(tag_corrs.items(), key=lambda x: x[1]) if v < -0.08][:8]

    # CSLS-debiased BGE nearest loved FICTION FILM for EVERY candidate (zero hubness, excludes docuseries!)
    loved_tr_mask = (
        (y_raw >= 4.0)
        & (tr_df["titleType"].to_numpy() == "movie")
        & (~tr_df["genres"].str.contains("Documentary", na=False).to_numpy())
    )
    loved_tr_df = tr_df[loved_tr_mask].reset_index(drop=True)
    loved_tr_bge = tr_bge[loved_tr_mask]
    loved_tr_y = y_raw[loved_tr_mask]
    sim_cand_loved = cand_bge @ loved_tr_bge.T
    top_hub_k = min(200, len(cand_df))
    r_loved = np.partition(sim_cand_loved, -top_hub_k, axis=0)[-top_hub_k:, :].mean(axis=0)
    r_cand = np.partition(sim_cand_loved, -10, axis=1)[:, -10:].mean(axis=1)
    csls = 2.0 * sim_cand_loved - r_cand[:, None] - r_loved[None, :]
    best_loved_idx = np.argmax(csls, axis=1)

    fav_dirs_sorted = sorted([(d, w) for d, (w, c) in dir_aff_full.items() if w > 0.18 and c >= 2], key=lambda x: -x[1])
    dis_dirs_sorted = sorted([(d, w) for d, (w, c) in dir_aff_full.items() if w < -0.25 and c >= 2], key=lambda x: x[1])
    fav_dir_lookup = {d: round(w, 3) for d, w in fav_dirs_sorted[:25]}
    dis_dir_lookup = {d: round(w, 3) for d, w in dis_dirs_sorted[:15]}
    fav_dir_names = [d for d, _ in fav_dirs_sorted[:10]]
    dis_dir_names = [d for d, _ in dis_dirs_sorted[:6]]

    def to_pick(idx: int, mood_rank_score: float) -> dict[str, Any]:
        row = cand_df.iloc[idx]
        g_row = cand_gen[idx] if float(cand_gen[idx].max()) > 0.01 else None
        traits = pick_clean_traits(row, g_row, clean_genome_tags, tag_corrs, max_traits=2)
        sl_i = int(best_loved_idx[idx])
        sl_row = loved_tr_df.iloc[sl_i]
        sim_loved = [{"title": str(sl_row["title"]), "year": int(sl_row["year"]), "rating": float(loved_tr_y[sl_i])}]

        director = str(row["primary_director"])
        is_fav = director in fav_dir_lookup
        tw_c = int(row["twin_count"])
        tw_l = int(round(float(row["twin_love_raw"])))
        c_cnt = int(row["circle_count"])
        c_avg = float(row["circle_avg"])
        pred_r = float(row["predRating"])
        mp_p = float(row["masterpieceProb"])
        imdb_r = float(row["imdbRating"])
        country = str(row["primary_country"])

        if is_fav:
            badge = "auteur"
        elif (c_cnt >= 4 and c_avg >= 3.6) or (tw_c >= 15 and tw_l >= 72):
            badge = "twin"
        else:
            badge = "neural"

        r_fa, r_en = format_reasons(
            pred_r, mp_p, director, is_fav, tw_c, tw_l, traits, sim_loved, imdb_r, country,
            circle_cnt=c_cnt, circle_avg=c_avg,
        )
        item: dict[str, Any] = {
            "title": str(row["title"]),
            "year": int(row["year"]),
            "imdbId": str(row["tconst"]),
            "director": director,
            "genres": [g.strip() for g in str(row["genres"]).split(",") if g.strip()][:3],
            "runtime": int(row["runtime"]),
            "imdbRating": round(imdb_r, 1),
            "predRating": round(pred_r, 2),
            "score": round(float(mood_rank_score), 3),
            "masterpieceProb": round(mp_p, 3),
            "twinCount": tw_c,
            "twinLovePct": tw_l,
            "similarLoved": sim_loved,
            "badge": badge,
            "reasonFa": r_fa,
            "reasonEn": r_en,
            "traits": traits,
        }
        if c_cnt >= 2 and c_avg > 0:
            item["circleCount"] = c_cnt
            item["circleAvg"] = round(c_avg, 2)
        ot = str(row["originalTitle"] or "").strip()
        if ot and norm_title(ot) != norm_title(row["title"]):
            item["originalTitle"] = ot
        if int(row["tmdbId"]) > 0:
            item["tmdbId"] = int(row["tmdbId"])
        if country:
            item["country"] = country
        return item

    # ==========================================================================
    # Curate 6 Distinct, Era-Balanced Semantic Moods + 6 Decade Pools
    # ==========================================================================
    print("\n[curate] Curating 6 distinct era-balanced semantic moods + 6 decade pools...", flush=True)
    # Playability gate for main pools (ensures high match rate on 30nama & DownloadRooz!)
    is_fav_dir_cand = cand_df["primary_director"].isin(fav_dir_lookup)
    is_circle_playable = (cand_df["circle_count"] >= 4) & (cand_df["numVotes"] >= 800)
    playable_ok = (
        ((cand_df["year"] <= 2022) & ((cand_df["numVotes"] >= 4500) | (cand_df["ml_count"] >= 25) | (is_fav_dir_cand & (cand_df["numVotes"] >= 1500)) | is_circle_playable))
        | ((cand_df["year"] >= 2023) & (cand_df["tmdbId"] > 0) & ((cand_df["numVotes"] >= 3500) | (is_fav_dir_cand & (cand_df["numVotes"] >= 1200)) | ((cand_df["numVotes"] >= 2000) & (cand_df["tmdb_votes"] >= 150)) | is_circle_playable))
    )
    non_doc = ~cand_df["genres"].str.contains("Documentary", na=False)
    cand_df["score_forYou"] = cand_df["predRating"] + 0.45 * cand_df["masterpieceProb"]

    # Era-aware rating floor helper so 2010s/2020s (which average ~0.4★ lower on raw scale) are never starved!
    def era_floor(base_old: float, base_mod: float) -> pd.Series:
        return cand_df["predRating"] >= np.where(cand_df["year"] >= 2010, base_mod, base_old)

    # 1. For You (Balanced across ALL 7 eras including 1970s & 2010s–2020s!)
    fy_pool = cand_df[non_doc & playable_ok & era_floor(3.30, 3.00)].copy()
    fy_quotas = {"pre1970": 24, "1970s": 18, "1980s": 20, "1990s": 22, "2000s": 22, "2010s": 22, "2020s": 22}
    fy_idx = curate_era_balanced(fy_pool, "score_forYou", 150, fy_quotas, max_per_dir=3, max_per_dir_top=2)
    fy_top30_set = set(fy_idx[:30])

    # 2. Arthouse (International festival / auteur craft, non-blockbuster, crisp novelty offset from For You top 30)
    is_intl_art = cand_df["primary_country"].isin(ARTHOUSE_COUNTRIES) | (cand_df["original_language"].str.lower() != "en")
    is_blockbuster = (cand_df["numVotes"] > 450_000) & (~is_fav_dir_cand)
    art_df = cand_df[
        non_doc & playable_ok & (~is_blockbuster)
        & (cand_df["genres"].str.contains("Drama|Mystery|History|Romance|Fantasy", na=False))
        & (~cand_df["genres"].str.contains("Action|Sci-Fi", na=False) | (cand_df["sim_arthouse"] >= 0.62))
        & era_floor(3.20, 2.90)
    ].copy()
    art_novelty = np.array([-0.28 if i in fy_top30_set else 0.0 for i in art_df.index], dtype=np.float32)
    art_df["score_arthouse"] = (
        art_df["predRating"]
        + 0.45 * art_df["masterpieceProb"]
        + 2.8 * (art_df["sim_arthouse"] - float(art_df["sim_arthouse"].median()))
        + 0.28 * is_intl_art.loc[art_df.index].astype(np.float32)
        + art_novelty
    )
    art_quotas = {"pre1970": 22, "1970s": 18, "1980s": 18, "1990s": 20, "2000s": 20, "2010s": 22, "2020s": 20}
    art_idx = curate_era_balanced(art_df, "score_arthouse", 140, art_quotas, max_per_dir=2, max_per_dir_top=2)

    # 3. Thriller (STRICTLY genuine Thriller / Film-Noir / Suspense Crime — era-aware floor so 2010s/2020s fill!)
    thr_genre_strict = cand_df["genres"].str.contains("Thriller|Film-Noir", na=False) | (
        cand_df["genres"].str.contains("Crime", na=False) & cand_df["genres"].str.contains("Mystery|Drama", na=False)
    )
    thr_df = cand_df[
        non_doc & playable_ok & thr_genre_strict
        & (~cand_df["genres"].str.contains("Comedy|Animation|Family|Musical|Romance", na=False))
        & (cand_df["sim_thriller"] >= float(np.quantile(cand_df["sim_thriller"], 0.58)))
        & era_floor(3.05, 2.75)
    ].copy()
    thr_df["score_thriller"] = (
        thr_df["predRating"]
        + 0.40 * thr_df["masterpieceProb"]
        + 3.0 * (thr_df["sim_thriller"] - float(thr_df["sim_thriller"].median()))
    )
    thr_quotas = {"pre1970": 22, "1970s": 18, "1980s": 18, "1990s": 20, "2000s": 22, "2010s": 20, "2020s": 20}
    thr_idx = curate_era_balanced(thr_df, "score_thriller", 140, thr_quotas, max_per_dir=2, max_per_dir_top=2)

    # 4. Hidden Gem (Genuine underseen discoveries: playable yet NOT IMDb Top-100 canon, crisp novelty from For You!)
    vote_ceil = np.where(cand_df["year"] < 1980, 32_000, np.where(cand_df["year"] < 2005, 45_000, 55_000))
    vote_floor = np.where(cand_df["year"] >= 2023, 800, 2_200)
    hg_df = cand_df[
        non_doc & playable_ok
        & (cand_df["numVotes"] >= vote_floor)
        & (cand_df["numVotes"] <= vote_ceil)
        & (cand_df["imdbRating"] >= 7.0)
        & era_floor(3.15, 2.85)
    ].copy()
    hg_novelty = np.array([-0.30 if i in fy_top30_set else 0.0 for i in hg_df.index], dtype=np.float32)
    hg_df["score_hiddenGem"] = (
        hg_df["predRating"]
        + 0.50 * hg_df["masterpieceProb"]
        + 0.18 * np.clip((10.3 - np.log1p(hg_df["numVotes"])) / 2.8, 0.0, 1.0)
        + hg_novelty
    )
    hg_quotas = {"pre1970": 20, "1970s": 18, "1980s": 20, "1990s": 20, "2000s": 20, "2010s": 22, "2020s": 20}
    hg_idx = curate_era_balanced(hg_df, "score_hiddenGem", 140, hg_quotas, max_per_dir=2, max_per_dir_top=2)

    # 5. Light (STRICTLY Comedy / Animation / Musical / Family with high BGE warmth & LOW bleakness — era-aware!)
    light_genre_req = cand_df["genres"].str.contains("Comedy|Animation|Musical|Family", na=False)
    light_genre_ban = cand_df["genres"].str.contains("Horror|Thriller|Film-Noir|War|Crime", na=False)
    bleak_cut = float(np.quantile(cand_df["sim_bleak"], 0.58))
    light_cut = float(np.quantile(cand_df["sim_light"], 0.58))
    lit_df = cand_df[
        non_doc & playable_ok & light_genre_req & (~light_genre_ban)
        & (cand_df["sim_light"] >= light_cut)
        & (cand_df["sim_bleak"] <= bleak_cut)
        & ((cand_df["sim_light"] - cand_df["sim_bleak"]) >= 0.025)
        & (cand_df["runtime"] <= 130)
        & era_floor(3.00, 2.70)
    ].copy()
    lit_df["score_light"] = (
        lit_df["predRating"]
        + 0.35 * lit_df["masterpieceProb"]
        + 3.5 * (lit_df["sim_light"] - lit_df["sim_bleak"])
    )
    lit_quotas = {"pre1970": 20, "1970s": 16, "1980s": 20, "1990s": 22, "2000s": 22, "2010s": 20, "2020s": 20}
    lit_idx = curate_era_balanced(lit_df, "score_light", 140, lit_quotas, max_per_dir=2, max_per_dir_top=2)

    # 6. Short (Tight cinema strictly 60..100 min, 1930+, era-aware floor so 2010s/2020s fill!)
    sh_df = cand_df[
        non_doc & playable_ok
        & (cand_df["runtime"] >= 60)
        & (cand_df["runtime"] <= 100)
        & (cand_df["year"] >= 1930)
        & era_floor(3.15, 2.72)
    ].copy()
    sh_df["score_short"] = sh_df["predRating"] + 0.45 * sh_df["masterpieceProb"]
    sh_quotas = {"pre1970": 20, "1970s": 18, "1980s": 18, "1990s": 20, "2000s": 20, "2010s": 22, "2020s": 22}
    sh_idx = curate_era_balanced(sh_df, "score_short", 140, sh_quotas, max_per_dir=2, max_per_dir_top=2)

    moods_out = {
        "forYou": [to_pick(i, float(fy_pool.at[i, "score_forYou"])) for i in fy_idx],
        "arthouse": [to_pick(i, float(art_df.at[i, "score_arthouse"])) for i in art_idx],
        "thriller": [to_pick(i, float(thr_df.at[i, "score_thriller"])) for i in thr_idx],
        "hiddenGem": [to_pick(i, float(hg_df.at[i, "score_hiddenGem"])) for i in hg_idx],
        "light": [to_pick(i, float(lit_df.at[i, "score_light"])) for i in lit_idx],
        "short": [to_pick(i, float(sh_df.at[i, "score_short"])) for i in sh_idx],
    }

    decades_out: dict[str, list[dict[str, Any]]] = {}
    dec_specs = [
        ("2020s", (cand_df["year"] >= 2020)),
        ("2010s", (cand_df["year"] >= 2010) & (cand_df["year"] <= 2019)),
        ("2000s", (cand_df["year"] >= 2000) & (cand_df["year"] <= 2009)),
        ("1990s", (cand_df["year"] >= 1990) & (cand_df["year"] <= 1999)),
        ("1980s", (cand_df["year"] >= 1980) & (cand_df["year"] <= 1989)),
        ("classic", (cand_df["year"] < 1980)),
    ]
    for dkey, dmask in dec_specs:
        dsub = cand_df[non_doc & playable_ok & dmask].sort_values("score_forYou", ascending=False)
        picked_d: list[int] = []
        dcnt: dict[str, int] = collections.defaultdict(int)
        for idx in dsub.index.tolist():
            d = dsub.at[idx, "primary_director"]
            if d and dcnt[d] >= 2:
                continue
            picked_d.append(idx)
            if d:
                dcnt[d] += 1
            if len(picked_d) >= 120:
                break
        decades_out[dkey] = [to_pick(i, float(dsub.at[i, "score_forYou"])) for i in picked_d]

    genre_weights_out = {g: round(w, 3) for g, (w, _) in sorted(gen_aff_full.items())}
    dir_weights_out = {**fav_dir_lookup, **dis_dir_lookup}
    dec_weights_out = {}
    for dec_y in range(1930, 2030, 10):
        m = (tr_years >= dec_y) & (tr_years < dec_y + 10)
        if m.sum() >= 5:
            raw_d = float(y_raw[m].mean()) - global_mean
            dec_weights_out[f"{dec_y}s"] = round(float(np.clip(raw_d * 0.20, -0.15, 0.15)), 3)

    fav_countries_top = [c for c, (w, cnt) in sorted(ctry_aff_full.items(), key=lambda x: -x[1][0]) if w > 0.05 and cnt >= 5][:6]
    top_genres_pos = [f"{g} ({w:+.2f})" for g, (w, _) in sorted(gen_aff_full.items(), key=lambda x: -x[1][0]) if w > 0.04][:5]

    ver_num = 6 if has_circle_data else 5
    circle_blurb_fa = f"، {cand_circle_disp['active_raters']} فالوئینگ لترباکسد ({cand_circle_disp['total_matched_ratings']:,} رأی)" if has_circle_data else ""
    circle_blurb_en = f" + {cand_circle_disp['active_raters']} Letterboxd followed critics ({cand_circle_disp['total_matched_ratings']:,} ratings)" if has_circle_data else ""
    summary_fa = (
        f"مدل عصبی چندوجهی v{ver_num} روی {len(tr_df)} فیلم امتیازدهی‌شده{circle_blurb_fa}، 32 میلیون رأی واقعی (EASE^R) "
        f"و امبدینگ معنایی BGE آموزش دید (دقت CV r={m_rep['pearson']:.2f} · همبستگی درون‌دهه {m_rep['withinDecadeSpearman']:.2f} · "
        f"{int(round(m_rep['topDecileHitRate']*100))}٪ موفقیت در ۱۰٪ برتر). "
        f"اوج علاقه به {', '.join(fav_dir_names[:4])} و حال‌وهوای {', '.join(pos_tags[:4])}."
    )
    summary_en = (
        f"Trained v{ver_num} Multi-Modal Neural + EASE^R ensemble over {len(tr_df)} rated films{circle_blurb_en} × 32M real ratings "
        f"(CV r={m_rep['pearson']:.2f}, within-decade ρ={m_rep['withinDecadeSpearman']:.2f}, "
        f"{int(round(m_rep['topDecileHitRate']*100))}% top-decile hit rate). "
        f"Strong affinity for {', '.join(fav_dir_names[:4])} and {', '.join(pos_tags[:4])}."
    )

    stats_out: dict[str, Any] = {
        "ratedFilms": len(profile["ratings"]),
        "matchedImdb": len(tr_df),
        "matchedMl": int((tr_df["ml_count"] > 0).sum()),
        "universeSize": int(len(cand_df)),
        "totalRatingsCorpus": int(cf["total_corpus"][0]),
        "tasteTwins": int(cf["num_twins"][0]),
        "avgTwinCorr": round(float(cf["avg_twin_corr"][0]), 3),
        "cvRmse": round(m_final["rmse"], 3),
        "cvMae": round(m_final["mae"], 3),
        "cvPearson": round(m_rep["pearson"], 3),
        "cvSpearman": round(m_rep["spearman"], 3),
        "cvWithinDecadeSpearman": round(m_rep["withinDecadeSpearman"], 3),
        "cvNdcg50": round(m_rep["ndcg50"], 3),
        "topDecileHitRate": round(m_rep["topDecileHitRate"], 3),
        "topDecileMasterpieceRate": round(m_rep["topDecileMasterpieceRate"], 3),
        "topDecileAvgRating": round(m_rep["topDecileAvgRating"], 2),
        "ensembleWeights": {
            "cinephileNet": round(float(w_full[0]), 4),
            "easeTwinCf": round(float(w_full[1]), 4),
            "multiModalSvr": round(float(w_full[2]), 4),
            "extraTrees": round(float(w_full[3]), 4),
            "lightgbm": round(float(w_full[4]), 4),
        },
        "coldStartWeights": {
            "cinephileNetContent": round(float(w_cs[0]), 4),
            "svrContent": round(float(w_cs[1]), 4),
            "extraTreesContent": round(float(w_cs[2]), 4),
            "lightgbmContent": round(float(w_cs[3]), 4),
        },
        "models": [
            "CinephileNet Multi-Modal PyTorch (BGE-384 + Letterboxd Circle + 32M CF + Dual Head)" if has_circle_data else "CinephileNet Multi-Modal PyTorch (BGE-384 + Clean CF + Dual Head)",
            "Letterboxd Following Circle Taste-Twins + Multivariate Circle Ridge" if has_circle_data else "Full-Matrix EASE^R + SVD-64 + Clean Genome-982 + 400 Twins (32M)",
            "Full-Matrix EASE^R + SVD-64 + Clean Genome-982 + 400 Twins (32M)",
            "Energy-Balanced Multi-Modal RBF-SVR + ExtraTrees + LightGBM",
            "3-Regime Availability-Aware Stacking (Circle+CF / Circle-Modern / No-Circle v5 Fallback)",
        ],
    }
    if has_circle_data:
        stats_out["followingAccounts"] = cand_circle_disp["following_count"]
        stats_out["followingActiveRaters"] = cand_circle_disp["active_raters"]
        stats_out["followingRatings"] = cand_circle_disp["total_matched_ratings"]
        stats_out["followingMatchedMovies"] = cand_circle_disp["matched_movies"]
        stats_out["followingTop10Corr"] = cand_circle_disp["avg_top10_corr"]
        stats_out["followingTopTwins"] = cand_circle_disp["top_twins"]
        stats_out["v5BaselineCvPearson"] = round(m_v5_base["pearson"], 3)
        stats_out["v5BaselineCvRmse"] = round(m_v5_base["rmse"], 3)

    model_json = {
        "version": ver_num,
        "user": profile["user"],
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stats": stats_out,
        "dna": {
            "summaryFa": summary_fa,
            "summaryEn": summary_en,
            "favoriteDirectors": fav_dir_names,
            "dislikedDirectors": dis_dir_names,
            "favoriteCountries": fav_countries_top,
            "positiveTags": pos_tags,
            "negativeTags": neg_tags,
            "favoriteEras": ["1950s", "1970s", "1960s", "1990s"],
            "formalSensibilities": pos_tags[:5],
            "cinemaMovements": top_genres_pos,
            "avoidPatterns": neg_tags[:5],
            "aestheticVibe": " · ".join(pos_tags[:3]),
        },
        "weights": {
            "directors": dir_weights_out,
            "genres": genre_weights_out,
            "decades": dec_weights_out,
        },
        "moods": moods_out,
        "decades": decades_out,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(model_json, f, ensure_ascii=False, separators=(",", ":"))
    size_kb = os.path.getsize(args.out) / 1024.0
    print(f"\n[done] Wrote v{ver_num} model -> {args.out} ({size_kb:.1f} KB) in {time.time()-t_start:.1f}s")
    for m, arr in moods_out.items():
        decs = collections.Counter(decade_bucket(x["year"]) for x in arr)
        print(f"  Mood {m:10s}: n={len(arr):3d} | decs={dict(sorted(decs.items()))} | top5={[(x['title'], x['year'], x['predRating']) for x in arr[:5]]}")
    for dk, arr in decades_out.items():
        print(f"  Decade {dk:8s}: n={len(arr):3d} | top5={[(x['title'], x['year'], x['predRating'], x['director']) for x in arr[:5]]}")


if __name__ == "__main__":
    main()

