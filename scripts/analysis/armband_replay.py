"""
The armband rules compared on the season replay: team_optimizer.CAPTAIN_COVER "fitted" (a doubtful
captain's chance of playing is the fitted factor his points already assume) against "chance" (FPL's
chance itself, the rule before 2026-11-24, which counted a doubt twice in his favour).

The armband changes nothing else (transfers, bank and chips don't depend on it), so this is an exact
paired comparison on the same teams:
  * planner  the ML manager's planner plays each season from each start gameweek (manager_replay's
             `default`, from `project` output); at every gameweek both rules pick the captain and vice
             of the planner's XI, and each is scored with that gameweek's actual points (auto-subs,
             vice-captain, triple captain as FPL scores them)
  * totw     the predicted Team of the Week at every deadline (season_service.predicted_selection, the
             squad the model's saved pick and the ML manager's first squad come from), its XI's armband
             under each rule

    python -m scripts.analysis.armband_replay --proj 'proj_*' --start-gws 1,5,9,13 --out armband.json

Reports the gameweeks where the rules disagree and the difference in points. The fitted factors
(ml.snapshots.DOUBT_POINTS) were fitted on folds that include 2022-23..2024-25, so for those seasons
the q_c values are mildly in-sample.
"""
import argparse
import contextlib
import glob
import json
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from scripts.analysis import manager_replay as rp
from services import fpl_manager as fm
from services import fpl_manager_planner as planner
from services import season_service as ss
from services import team_optimizer as opt

RULES = ("fitted", "chance")


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


@contextlib.contextmanager
def cover(rule: str):
    old = opt.CAPTAIN_COVER
    opt.CAPTAIN_COVER = rule
    try:
        yield
    finally:
        opt.CAPTAIN_COVER = old


def armbands(cands: List[opt.Candidate]) -> Dict[str, tuple]:
    """{rule: (captain id, vice id)} for an XI."""
    out = {}
    for rule in RULES:
        with cover(rule):
            c, v = opt.pick_captains(cands)
        out[rule] = (c.id, v.id if v else None)
    return out


def with_armband(entry: Dict[str, Any], captain: int, vice: Optional[int]) -> Dict[str, Any]:
    return dict(entry, squad=[dict(p, captain=int(p["element"]) == captain,
                                   vice_captain=vice is not None and int(p["element"]) == vice)
                              for p in entry["squad"]])


def points_of(entry, actual) -> int:
    return int(fm.score_entry(entry, actual, {"finished": True}, [], 0)["points"])


def planner_paths(data: Dict[str, Any], starts: List[int]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    def decide(current, projections, rules, gw, chips, *, state, actual, **kwargs):
        entry = planner.plan(current, projections, rules, gw, chips, **kwargs)
        pool = {p.element: p for p in planner.build_pool(current, projections, [gw])}
        xi = [int(p["element"]) for p in entry["squad"] if p["role"] == "starter"]
        cands = [opt.Candidate(id=str(e), position=pool[e].position, team=pool[e].team,
                               points=float(next(p["predicted_points"] for p in entry["squad"]
                                                 if int(p["element"]) == e)),
                               p_play=pool[e].p_play, opponents=pool[e].opponents) for e in xi]
        picks = armbands(cands)
        row = {"season": data["season"], "start": start, "gameweek": gw, "chip": entry.get("chip")}
        for rule, (c, v) in picks.items():
            row[rule] = {"captain": pool[int(c)].web_name, "p_play": pool[int(c)].p_play,
                         "projected": float(pool[int(c)].points[0]),
                         "points": points_of(with_armband(entry, int(c), int(v) if v else None), actual)}
        rows.append(row)
        live = picks[opt.CAPTAIN_COVER]
        return with_armband(entry, int(live[0]), int(live[1]) if live[1] else None)

    for start in starts:
        log(f"planner {data['season']} from GW{start}")
        rp.play_season(data, "default", start, decide=decide, label="armband")
    return rows


def totw(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    preds = data["predictions"]
    actual = {int(g): {int(e): {"points": int(p), "minutes": int(m)} for e, p, m in
                       zip(d["element"], d["points"], d["minutes"])}
              for g, d in data["actual"].groupby("gameweek")}
    for gw, p in preds.groupby("deadline_gw"):
        selection, _ = ss.predicted_selection(p.to_dict("records"))
        cands = list(selection.starters)
        by_id = {c.id: c for c in cands}
        picks = armbands(cands)
        row = {"season": data["season"], "gameweek": int(gw)}
        for rule, (c, v) in picks.items():
            row[rule] = {"captain": c, "vice": v, "p_play": by_id[c].p_play, "projected": by_id[c].points,
                         "points": _armband_points(c, v, actual.get(int(gw), {}), p)}
        rows.append(row)
    return rows


def _armband_points(captain_id, vice_id, actual, preds: pd.DataFrame) -> int:
    """The armband's extra points: the captain's points again, or the vice's when the captain didn't play.
    Candidate ids in predicted_selection are names; the predictions map them to elements."""
    element = dict(zip(preds["name"], preds["element"]))

    def got(name):
        e = element.get(name)
        return actual.get(int(e)) if e is not None and not pd.isna(e) else None

    c = got(captain_id)
    if c and c["minutes"] > 0:
        return int(c["points"])
    v = got(vice_id) if vice_id else None
    return int(v["points"]) if v and v["minutes"] > 0 else 0


def paired_ci(d, n_boot=2000, seed=0):
    d = np.asarray(d, dtype=float)
    if not len(d):
        return float("nan"), float("nan"), float("nan")
    boots = d[np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def report(rows: List[Dict[str, Any]], what: str) -> List[str]:
    diffs = [r["fitted"]["points"] - r["chance"]["points"] for r in rows]
    changed = [r for r in rows if r["fitted"]["captain"] != r["chance"]["captain"]]
    m, lo, hi = paired_ci(diffs)
    lines = [f"## {what}", "",
             f"{len(rows)} gameweeks; the rules chose different captains in {len(changed)}. "
             f"Fitted minus chance: {sum(diffs):+d} points, {m:+.3f} a gameweek [{lo:+.3f}, {hi:+.3f}] "
             "(95% bootstrap over gameweeks).", ""]
    if changed:
        lines += ["| Season | Start | GW | Fitted rule's captain | Pts | Old rule's captain | Pts |", "|---|---|---|---|---|---|---|"]
        for r in changed:
            f, c = r["fitted"], r["chance"]
            lines.append(f"| {r['season']} | {r.get('start', '-')} | {r['gameweek']} | {f['captain']} "
                         f"({f['projected']:.2f}, {round(f['p_play'] * 100)}%) | {f['points']} | {c['captain']} "
                         f"({c['projected']:.2f}, {round(c['p_play'] * 100)}%) | {c['points']} |")
    return lines + [""]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--proj", required=True, help="manager_replay project prefixes (glob)")
    ap.add_argument("--start-gws", type=rp.parse_gws, default=[1, 5, 9, 13])
    ap.add_argument("--skip-planner", action="store_true", help="only the Team of the Week (no MILP plans)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    prefixes = sorted(p[:-len(".json")] for p in glob.glob(args.proj + ".json"))
    out = {"planner": [], "totw": []}
    for prefix in prefixes:
        data = rp.load_projected(prefix)
        out["totw"] += totw(data)
        if not args.skip_planner:
            out["planner"] += planner_paths(data, args.start_gws)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, default=str)
    lines = ["# Armband rules on the replay: fitted cover against FPL's chance", ""]
    if out["planner"]:
        lines += report(out["planner"], "ML manager (planner paths)")
    lines += report(out["totw"], "Predicted Team of the Week (armband points only)")
    text = "\n".join(lines)
    with open(args.out.rsplit(".", 1)[0] + ".md", "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
