from __future__ import annotations

import numpy as np
import pandas as pd


def kalman_2018(df: pd.DataFrame, param: tuple[float, float, float]) -> pd.DataFrame:
    q, q1, q2 = param
    rows = []
    m = np.zeros(2)
    s = np.zeros(2)
    previous_block = None
    for idx, row in df.reset_index(drop=True).iterrows():
        block = int(row["block"])
        if idx == 0 or block != previous_block:
            m = np.array([0.0, 0.0])
            s = np.array([q1, q2], dtype=float)
        rows.append(
            {
                "m1": m[0],
                "m2": m[1],
                "s1": s[0],
                "s2": s[1],
            }
        )
        c = int(row["choice"]) - 1
        r = float(row["reward"])
        k = s[c] / (s[c] + q) if (s[c] + q) != 0 else 0.0
        err = r - m[c]
        m[c] = m[c] + k * err
        s[c] = s[c] - k * s[c]
        previous_block = block
    return pd.DataFrame(rows, index=df.index)


def kalman_uncertainty_2019(df: pd.DataFrame) -> pd.DataFrame:
    variance = np.full((len(df), 2), 0.00001)
    cond = df["cond"].astype(int).to_numpy()
    variance[(cond == 1) | (cond == 3), 0] = 16.0
    variance[(cond == 2) | (cond == 3), 1] = 16.0

    rows = []
    m = np.zeros(2)
    s = np.zeros(2)
    previous_block = None
    reset = df.reset_index(drop=True)
    for idx, row in reset.iterrows():
        block = int(row["block"])
        if idx == 0 or block != previous_block:
            m = np.array([0.0, 0.0])
            s = np.array([100.0, 100.0])
        rows.append(
            {
                "m1": m[0],
                "m2": m[1],
                "s1": s[0],
                "s2": s[1],
            }
        )
        c = int(row["choice"]) - 1
        r = float(row["reward"])
        q = variance[idx, c]
        k = s[c] / (s[c] + q)
        err = r - m[c]
        m[c] = m[c] + k * err
        s[c] = s[c] - k * s[c]
        previous_block = block
    return pd.DataFrame(rows, index=df.index)
