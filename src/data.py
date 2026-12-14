"""Step 2 - Data: verify FinAccess 2024 and build the behaviour matrix plus a profile table."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from src import config

FEATURES = list(config.BEHAVIOUR.values()) + config.DIGITAL


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load() -> pd.DataFrame:
    """One row per adult: 0/1 behaviour columns plus profile columns. Cached as parquet."""
    if config.PROCESSED_FILE.exists():
        return pd.read_parquet(config.PROCESSED_FILE)
    import pyreadstat

    if not config.RAW_FILE.exists():
        raise FileNotFoundError(f"Put 2024_Finaccess_Publicdata.dta in {config.RAW_DIR} (see README).")
    if sha256(config.RAW_FILE) != config.RAW_SHA256:
        raise ValueError("The file does not match the official FinAccess 2024 public file.")
    raw, _ = pyreadstat.read_dta(config.RAW_FILE, usecols=list(config.BEHAVIOUR) + ["S2__2", "S3", "S7_5"] + list(config.PROFILE_COLUMNS))
    lab, _ = pyreadstat.read_dta(config.RAW_FILE, usecols=list(config.PROFILE_COLUMNS), apply_value_formats=True)
    keep = (raw["filt"] == 1).to_numpy()
    raw, lab = raw[keep].reset_index(drop=True), lab[keep].reset_index(drop=True)
    df = lab.rename(columns=config.PROFILE_COLUMNS).drop(columns="adult")
    df["financial_health_score"] = raw["new_fh_score"].astype(float)
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    for code, name in config.BEHAVIOUR.items():
        df[name] = (raw[code].fillna(0) == 1).astype(np.int8)
    df["Smartphone"] = (raw["S2__2"] == 1).astype(np.int8)
    df["Internet weekly or more"] = raw["S3"].isin([1, 2]).astype(np.int8)
    df["Confident with apps"] = (raw["S7_5"] >= 3).astype(np.int8)
    for c in ["county", "urban_rural", "sex", "education", "wealth_quintile", "livelihood", "worry_daily_needs"]:
        df[c] = df[c].astype(str)
    config.PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.PROCESSED_FILE, index=False)
    return df


def matrix(df: pd.DataFrame) -> np.ndarray:
    return df[FEATURES].to_numpy(dtype=float)
