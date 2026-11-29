"""Blend two backtest variants' saved predictions into a new variant's .preds.parquet (and a copy
of the first variant's results JSON for its training info), so `ml_backtest score` scores the blend
without retraining. Seed s of the blend is w * a[s] + (1 - w) * b[s] for every protocol.

    python blend_preds.py chunk_v4_trees05 chunk_v4_mins3 v4_trees05 v4_mins3 0.5 v4_blend50
"""
import json
import sys

import numpy as np
import pandas as pd

stem_a, stem_b, va, vb, w, name = sys.argv[1:7]
w = float(w)
a = pd.read_parquet(f"{stem_a}.preds.parquet")
b = pd.read_parquet(f"{stem_b}.preds.parquet")
key = ["season", "GW", "fixture", "name", "team"]
assert len(a) == len(b) and (a[key].to_numpy() == b[key].to_numpy()).all(), "rows differ between the chunks"
assert (a["total_points"].to_numpy() == b["total_points"].to_numpy()).all()

out = a[[c for c in a.columns if not c.startswith("pred|")]].copy()
n = 0
for c in a.columns:
    if not c.startswith(f"pred|{va}|"):
        continue
    _, _, proto, seed = c.split("|")
    cb = f"pred|{vb}|{proto}|{seed}"
    if cb not in b:
        continue
    x, y = a[c].to_numpy(dtype=float), b[cb].to_numpy(dtype=float)
    out[f"pred|{name}|{proto}|{seed}"] = np.where(np.isnan(x) | np.isnan(y), np.nan, w * x + (1 - w) * y).astype("float32")
    n += 1
out.to_parquet(f"chunk_{name}.preds.parquet", index=False)

res = json.load(open(f"{stem_a}.json", encoding="utf-8"))
for r in res:
    if r["variant"] == va:
        r["variant"] = name
json.dump([r for r in res if r["variant"] == name], open(f"chunk_{name}.json", "w", encoding="utf-8"))
print(f"{name}: {n} prediction columns, {w:g} x {va} + {1 - w:g} x {vb}, {len(out)} rows")
