"""Puts OpenFPL's predictions next to production's saved backtest predictions for `ml_backtest score`,
and prints OpenFPL's own accuracy table (RMSE / MAE by outcome) for both.

    python openfpl_compare.py chunks <chunk_v4_trees05 stem> <openfpl.parquet> --season 2024-25 --max-gw 32
    python openfpl_compare.py table chunks/chunk_v4_trees05.preds.parquet chunks/chunk_openfpl.preds.parquet

`chunks` writes chunk_v4_trees05 (production: refit and early-stopping protocols, 5 seeds) and
chunk_openfpl (the same rows; OpenFPL's one prediction copied into each seed column, so the
seed-averaged tables compare the two ensembles) into the current directory, both cut to the
season's gameweeks up to --max-gw: vaastav's Understat files end on 2025-04-07, so OpenFPL's
inputs are complete only up to GW32. No .gw.parquet is written, so `score` can't reuse
production's full-season tables.
"""
import argparse
import json

import numpy as np
import pandas as pd

KEY = ["season", "GW", "fixture", "team", "name"]
PROTOS = ("refit", "es")


def _tokens(name) -> set:
    import unicodedata
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return set(s.replace("-", " ").split())


def join_rows(ref: pd.DataFrame, of: pd.DataFrame) -> np.ndarray:
    """OpenFPL's prediction for each production row. The backtest names a player by his latest
    FPL name (one name per FPL code), the history CSV by the season's spelling, so: the exact key
    first, then within the same fixture and club the unmatched row with the same position, points
    and minutes that shares a name word (or the only such row)."""
    ref = ref.reset_index(drop=True)
    of = of.reset_index(drop=True).assign(_i=lambda d: np.arange(len(d)))
    ref["_dup"] = ref.groupby(KEY).cumcount()
    of["_dup"] = of.groupby(KEY).cumcount()
    m = ref[KEY + ["_dup"]].reset_index().merge(of[KEY + ["_dup", "_i"]], on=KEY + ["_dup"], how="left")
    got = pd.Series(m["_i"].to_numpy(), index=m["index"])
    used = set(got.dropna().astype(int))
    fix = ["season", "GW", "fixture", "team"]
    pool = of[~of["_i"].isin(used)].groupby(fix)
    for i in got.index[got.isna()]:
        r = ref.loc[i]
        try:
            cand = pool.get_group(tuple(r[fix]))
        except KeyError:
            continue
        cand = cand[(cand["position"] == r["position"]) & (cand["total_points"] == r["total_points"])
                    & (cand["minutes"] == r["minutes"]) & ~cand["_i"].isin(used)]
        if cand.empty:
            continue
        share = cand["name"].map(lambda n: len(_tokens(n) & _tokens(r["name"])))
        if share.max() > 0:
            pick = cand.loc[share.idxmax(), "_i"]
        elif len(cand) == 1:
            pick = cand["_i"].iloc[0]
        else:
            continue
        got[i] = pick
        used.add(int(pick))
    out = np.full(len(ref), np.nan)
    ok = got.notna().to_numpy()
    out[ok] = of["openfpl"].to_numpy()[got[ok].astype(int).to_numpy()]
    return out


def cmd_chunks(a):
    ref = pd.read_parquet(a.ref + ".preds.parquet")
    keep = (ref["season"] == a.season) & (ref["GW"] <= a.max_gw)
    ref = ref[keep].reset_index(drop=True)
    pcols = [c for c in ref.columns if c.startswith("pred|v4_trees05|") and c.split("|")[2] in PROTOS]
    base = ref[[c for c in ref.columns if not c.startswith("pred|")]]
    ref = pd.concat([base, ref[pcols]], axis=1)
    of = pd.read_parquet(a.openfpl)
    pred = join_rows(ref, of)
    miss = np.isnan(pred)
    print(f"{len(ref)} production rows in {a.season} GW1-{a.max_gw}; OpenFPL has {(~miss).sum()} of them")
    ref, m = ref[~miss].reset_index(drop=True), pd.DataFrame({"openfpl": pred[~miss]})
    ref.to_parquet("chunk_v4_trees05.preds.parquet", index=False)
    out = ref[[c for c in ref.columns if not c.startswith("pred|")]].copy()
    seeds = sorted({int(c.split("|")[3]) for c in pcols})
    for proto in PROTOS:
        for s in seeds:
            out[f"pred|openfpl|{proto}|{s}"] = m["openfpl"].to_numpy(dtype="float32")
    out.to_parquet("chunk_openfpl.preds.parquet", index=False)
    res = json.load(open(a.ref + ".json", encoding="utf-8"))
    for r in res:
        r["folds"] = {k: v for k, v in r.get("folds", {}).items() if k == a.season}
        for key in ("tail_inseason", "cop_fit_inseason", "inseason"):
            r.pop(key, None)
    json.dump(res, open("chunk_v4_trees05.json", "w", encoding="utf-8"))
    json.dump([{"variant": "openfpl", "features": "OpenFPL released models (github.com/daniegr/OpenFPL)",
                "folds": {}}], open("chunk_openfpl.json", "w", encoding="utf-8"))


def _rows(y, p, minutes):
    cats = {"Zeros (didn't play)": minutes == 0, "Blanks (played, <=2)": (minutes > 0) & (y <= 2),
            "Tickers (3-4)": (y >= 3) & (y <= 4), "Haulers (5+)": y >= 5, "All rows": np.ones_like(y, bool)}
    out = {}
    for k, sel in cats.items():
        e = p[sel] - y[sel]
        out[k] = (int(sel.sum()), float(np.sqrt(np.mean(e ** 2))), float(np.mean(np.abs(e))), float(np.mean(e)))
    return out


def cmd_table(a):
    ref = pd.read_parquet(a.ref)
    of = pd.read_parquet(a.openfpl)
    y = ref["total_points"].to_numpy(dtype=float)
    mins = ref["minutes"].to_numpy(dtype=float)
    o = of[[c for c in of.columns if c.startswith("pred|openfpl|refit|")][0]].to_numpy(dtype=float)
    lines = ["## OpenFPL's accuracy table, production vs OpenFPL",
             "",
             "Seed-averaged production (refit and early-stopping protocols, both trained on seasons before the test "
             "season, as OpenFPL's models were) against OpenFPL's released ensemble, on the same player-fixture rows. "
             "RMSE / MAE / bias (prediction - actual), per OpenFPL's outcome groups.",
             ""]
    for label, sel in (("all", np.ones(len(ref), bool)),) + tuple(
            (p, (ref["position"] == p).to_numpy()) for p in ("GK", "DEF", "MID", "FWD")):
        lines += [f"### {label}", "", "| group | rows | OpenFPL | production refit | production es |", "|---|---|---|---|---|"]
        res = {"OpenFPL": _rows(y[sel], o[sel], mins[sel])}
        for proto in PROTOS:
            cols = [c for c in ref.columns if c.startswith(f"pred|v4_trees05|{proto}|")]
            res[proto] = _rows(y[sel], ref.loc[sel, cols].to_numpy(dtype=float).mean(axis=1), mins[sel])
        for k in res["OpenFPL"]:
            n = res["OpenFPL"][k][0]
            cells = [f"{r[k][1]:.3f} / {r[k][2]:.3f} / {r[k][3]:+.3f}" for r in (res["OpenFPL"], res["refit"], res["es"])]
            lines.append(f"| {k} | {n} | " + " | ".join(cells) + " |")
        lines.append("")
    txt = "\n".join(lines)
    print(txt)
    open(a.out, "w", encoding="utf-8").write(txt + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chunks")
    c.add_argument("ref")
    c.add_argument("openfpl")
    c.add_argument("--season", default="2024-25")
    c.add_argument("--max-gw", type=int, default=32)
    t = sub.add_parser("table")
    t.add_argument("ref")
    t.add_argument("openfpl")
    t.add_argument("--out", default="openfpl_table.md")
    a = ap.parse_args()
    (cmd_chunks if a.cmd == "chunks" else cmd_table)(a)


if __name__ == "__main__":
    main()
