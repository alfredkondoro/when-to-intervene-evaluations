"""
pipeline/02_source_cache.py
===========================
Step 2: Load all raw source files into memory once.

Loading each source file into a cache dictionary avoids repeated disk
reads during feature extraction (which would take hours). All source
DataFrames are parsed from JSON-like payloads into structured form with
an event_time column.

Input:  ROOT, valid_users list, SOURCES list
Output: CACHE dict { (user, source_id): DataFrame }
"""

import os
import ast
import time
import pandas as pd
from config import ROOT, SOURCES


def load_source(user: str, source_id: int) -> pd.DataFrame:
    """
    Parse a single source CSV for one user.

    Returns a DataFrame with columns:
        event_time (datetime), plus all payload keys flattened.
    Returns empty DataFrame if file missing or unparseable.
    """
    path = os.path.join(ROOT, user, f"source_{source_id}",
                        f"data_source_{source_id}.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        raw = pd.read_csv(path, header=None,
                          names=["source_id", "timestamp", "value"])
        records = []
        for val in raw["value"].dropna():
            try:
                payload = ast.literal_eval(str(val))
                ts = payload.get("timestamp", "")
                if ts:
                    payload["event_time"] = pd.to_datetime(ts, errors="coerce")
                    records.append(payload)
            except Exception:
                continue
        if not records:
            return pd.DataFrame()
        df = pd.DataFrame(records).dropna(subset=["event_time"])
        return df.sort_values("event_time").reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


def run(valid_users: list) -> dict:
    """
    Build source cache for all valid users.

    Parameters
    ----------
    valid_users : list of str

    Returns
    -------
    CACHE : dict { (user, source_id): pd.DataFrame }
    """
    print(f"[02] Building source cache for {len(valid_users)} users "
          f"across {len(SOURCES)} sources...")
    print("     Expected time: 5-15 minutes.")
    t0 = time.time()
    CACHE = {}

    for i, user in enumerate(valid_users):
        for sid in SOURCES:
            CACHE[(user, sid)] = load_source(user, sid)
        if (i + 1) % 20 == 0:
            elapsed = time.time() - t0
            remaining = elapsed / (i + 1) * (len(valid_users) - i - 1)
            print(f"     {i+1}/{len(valid_users)} cached "
                  f"({elapsed/60:.1f}m elapsed, "
                  f"~{remaining/60:.1f}m remaining)")

    print(f"[02] Cache complete in {(time.time()-t0)/60:.1f} min. "
          f"Total DataFrames: {len(CACHE)}")
    return CACHE
