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
    """Writes chunk_v4_trees05 and one chunk per --variant NAME=PATH into the current directory, on
    the production rows of --season between --min-gw and --max-gw that every variant has."""
    ref = pd.read_parquet(a.ref + ".preds.parquet")
    keep = (ref["season"] == a.season) & ref["GW"].between(a.min_gw, a.max_gw)
    ref = ref[keep].reset_index(drop=True)
    pcols = [c for c in ref.columns if c.startswith("pred|v4_trees05|") and c.split("|")[2] in PROTOS]
    base = ref[[c for c in ref.columns if not c.startswith("pred|")]]
    ref = pd.concat([base, ref[pcols]], axis=1)
    preds = {}
    for spec in a.variant:
        name, path = spec.split("=", 1)
        preds[name] = join_rows(ref, pd.read_parquet(path))
    miss = np.any([np.isnan(v) for v in preds.values()], axis=0)
    print(f"{len(ref)} production rows in {a.season} GW{a.min_gw}-{a.max_gw}; "
          + ", ".join(f"{k} has {(~np.isnan(v)).sum()}" for k, v in preds.items())
          + f"; scoring the {(~miss).sum()} all have")
    ref = ref[~miss].reset_index(drop=True)
    ref.to_parquet("chunk_v4_trees05.preds.parquet", index=False)
    seeds = sorted({int(c.split("|")[3]) for c in pcols})
    for name, v in preds.items():
        out = ref[[c for c in ref.columns if not c.startswith("pred|")]].copy()
        for proto in PROTOS:
            for s in seeds:
                out[f"pred|{name}|{proto}|{s}"] = v[~miss].astype("float32")
        out.to_parquet(f"chunk_{name}.preds.parquet", index=False)
        json.dump([{"variant": name, "features": "OpenFPL released models (github.com/daniegr/OpenFPL)",
                    "folds": {}}], open(f"chunk_{name}.json", "w", encoding="utf-8"))
    res = json.load(open(a.ref + ".json", encoding="utf-8"))
    for r in res:
        r["folds"] = {k: v for k, v in r.get("folds", {}).items() if k == a.season}
        for key in ("tail_inseason", "cop_fit_inseason", "inseason"):
            r.pop(key, None)
    json.dump(res, open("chunk_v4_trees05.json", "w", encoding="utf-8"))


def cmd_pool(a):
    """Seed-averaged per-gameweek differences (variant - ref) pooled over several res.gw.parquet
    files, with a gameweek bootstrap: one line per protocol and metric."""
    rng = np.random.default_rng(0)
    frames = [pd.read_parquet(p).assign(_file=i) for i, p in enumerate(a.files)]
    g = pd.concat(frames)
    g = g[g["seed"] == -1]
    lines = [f"## Pooled over {', '.join(a.labels)}: {a.variant} minus {a.ref}, seed-averaged, gameweek bootstrap",
             "", "| protocol | metric | gameweeks | difference [95% CI] |", "|---|---|---|---|"]
    for proto in PROTOS:
        x = g[g["proto"] == proto]
        v = x[x["variant"] == a.variant].set_index(["_file", "fold", "GW"])
        r = x[x["variant"] == a.ref].set_index(["_file", "fold", "GW"])
        idx = v.index.intersection(r.index)
        for m in ("rmse", "top20", "capt_fpl", "sq_xi", "sq_fpl", "top20_xp", "sq_xi_xp"):
            if m == "rmse":
                se_v, se_r, n = v.loc[idx, "se"].to_numpy(), r.loc[idx, "se"].to_numpy(), v.loc[idx, "rows"].to_numpy()
                ok = n > 0
                se_v, se_r, n = se_v[ok], se_r[ok], n[ok]
                stat = lambda i: np.sqrt(se_v[i].sum() / n[i].sum()) - np.sqrt(se_r[i].sum() / n[i].sum())
                k = len(n)
            else:
                if m not in v.columns:
                    continue
                d = (v.loc[idx, m] - r.loc[idx, m]).dropna().to_numpy()
                stat = lambda i, d=d: d[i].mean()
                k = len(d)
            if k == 0:
                continue
            est = stat(np.arange(k))
            boots = [stat(rng.integers(0, k, k)) for _ in range(2000)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            fmt = "{:+.4f}" if m == "rmse" else "{:+.3f}"
            lines.append(f"| {proto} | {m} | {k} | {fmt.format(est)} [{fmt.format(lo)}, {fmt.format(hi)}] |")
    txt = "\n".join(lines)
    print(txt)
    open(a.out, "w", encoding="utf-8").write(txt + "\n")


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
    ocol = [c for c in of.columns if c.startswith("pred|") and c.split("|")[2] == "refit"][0]
    o = of[ocol].to_numpy(dtype=float)
    lines = [f"## OpenFPL's accuracy table, production vs {ocol.split('|')[1]}{(': ' + a.title) if a.title else ''}",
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
    c.add_argument("--variant", action="append", required=True, help="NAME=predictions.parquet")
    c.add_argument("--season", default="2024-25")
    c.add_argument("--min-gw", type=int, default=1)
    c.add_argument("--max-gw", type=int, default=38)
    t = sub.add_parser("table")
    t.add_argument("ref")
    t.add_argument("openfpl")
    t.add_argument("--title", default="")
    t.add_argument("--out", default="openfpl_table.md")
    p = sub.add_parser("pool")
    p.add_argument("files", nargs="+")
    p.add_argument("--labels", nargs="+", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--ref", default="v4_trees05")
    p.add_argument("--out", default="pooled.md")
    a = ap.parse_args()
    {"chunks": cmd_chunks, "table": cmd_table, "pool": cmd_pool}[a.cmd](a)


if __name__ == "__main__":
    main()
