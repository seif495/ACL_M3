"""
Does following skilled managers help? The ML manager against its shadow, which adds the skilled
managers' ownership to every projection (pipeline/shadow_manager.py), on gameweeks nobody chose the
setting on.

    python -m scripts.analysis.skilled_ledger [--live-dir data/live] [--season 2026-27] [--json]

On the server, mount scripts/ into a one-off backend container (see shadow_ledger).

Two answers, both from files only:
  1. The teams: each scored gameweek's points (hits taken off) since the shadow started, the
     difference (shadow - ML manager), its running total and a bootstrap CI. One season of one team
     each is noisy: a difference of a few points a gameweek can be luck.
  2. The players, which is the sharper test: over the same gameweeks, how many points a player owned
     by every skilled manager scored beyond our prediction, against one owned by none (`own`), from
     the predictions saved before each deadline. The study's gameweeks gave +1.19 [+0.43, +1.94].
"""
import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from scripts.analysis.shadow_ledger import bootstrap_ci

MIN_PREDICTED = 2.0        # as in the study: players predicted at least this
N_BOOT = 4000


def team_rows(live_dir: str, season: str, first: int) -> List[Dict[str, Any]]:
    """Gameweeks from the fork on that both teams have scored."""
    from services.shadow_manager import scored_pairs

    rows, running = [], 0
    for pair in scored_pairs(live_dir, season, first):
        gw, a, b = pair["gameweek"], pair["ml_manager"], pair["shadow"]
        difference = int(b["result"]["points"]) - int(a["result"]["points"])
        running += difference
        squads = [{int(p["element"]) for p in e["squad"]} for e in (a, b)]
        rows.append({"gameweek": gw, "ml_manager": int(a["result"]["points"]), "shadow": int(b["result"]["points"]),
                     "difference": difference, "running": running, "shared_players": len(squads[0] & squads[1]),
                     "ml_manager_chip": a.get("chip"), "shadow_chip": b.get("chip"),
                     "ownership_used": bool((b.get("skilled_managers") or {}).get("ownership_gameweek"))})
    return rows


def player_rows(live_dir: str, season: str, first: int) -> pd.DataFrame:
    """Every player predicted MIN_PREDICTED+ in the finished gameweeks from `first`: the prediction
    saved before the deadline, the skilled managers' ownership one gameweek earlier, actual points."""
    from pipeline import skilled_managers as sm
    from services import model_review as mr

    out = []
    for gw in range(first, 39):
        path = os.path.join(live_dir, mr.PICKS_DIR, season, f"gw{gw:02d}_predictions.csv")
        event = mr.event_info(gw, season)
        ownership = sm.ownership(live_dir, season, gw - 1)
        if not (os.path.exists(path) and event.get("finished") and ownership):
            continue
        actual = mr.actual_by_element(gw, season)
        d = pd.read_csv(path, usecols=["element", "position", "predicted_points"])
        d = d[(d["predicted_points"] >= MIN_PREDICTED) & d["element"].isin(list(actual))].copy()
        d["points"] = [actual[int(e)]["points"] for e in d["element"]]
        d["own"] = d["element"].map(ownership).fillna(0.0)
        out.append(d.assign(gameweek=gw))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["element", "position", "predicted_points", "points", "own", "gameweek"])


def ownership_effect(rows: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0) -> Dict[str, Any]:
    """Points beyond the prediction per 100% ownership, comparing players of the same gameweek and
    position and holding the prediction itself, with a CI that resamples gameweeks."""
    gws = sorted(rows["gameweek"].unique())
    out: Dict[str, Any] = {"gameweeks": len(gws), "players": len(rows), "own": None, "lo": None, "hi": None}
    if not gws:
        return out
    group = [rows["gameweek"], rows["position"]]
    x = rows[["own", "predicted_points"]].astype(float)
    y = rows["points"].astype(float) - x["predicted_points"]
    x, y = (x - x.groupby(group).transform("mean")).to_numpy(), (y - y.groupby(group).transform("mean")).to_numpy()
    masks = [(rows["gameweek"] == g).to_numpy() for g in gws]
    xx = np.array([x[m].T @ x[m] for m in masks])
    xy = np.array([x[m].T @ y[m] for m in masks])

    def fit(index: np.ndarray) -> float:
        return float(np.linalg.lstsq(xx[index].sum(0), xy[index].sum(0), rcond=None)[0][0])

    out["own"] = fit(np.arange(len(gws)))
    if len(gws) > 1:
        rng = np.random.default_rng(seed)
        draws = [fit(rng.integers(0, len(gws), len(gws))) for _ in range(n_boot)]
        out["lo"], out["hi"] = (float(v) for v in np.quantile(draws, [0.025, 0.975]))
    return out


def _signed(value: Optional[float], digits: int = 2) -> str:
    return "-" if value is None else f"{value:+.{digits}f}"


def format_report(fork: Dict[str, Any], rows: List[Dict[str, Any]], teams: Dict[str, Any],
                  players: Dict[str, Any]) -> str:
    lines = [f"Shadow ML manager since GW{fork['gameweek']} (bonus: {fork['strength']:g} points per 100% ownership)", "",
             f"{'GW':>3}  {'ML manager':>10}  {'shadow':>6}  {'diff':>5}  {'running':>7}  {'shared':>6}  chips"]
    for r in rows:
        chips = f"{r['ml_manager_chip'] or '-'} / {r['shadow_chip'] or '-'}"
        note = "" if r["ownership_used"] else "  (no ownership data, plain projections)"
        lines.append(f"{r['gameweek']:>3}  {r['ml_manager']:>10}  {r['shadow']:>6}  {r['difference']:>+5}  "
                     f"{r['running']:>+7}  {r['shared_players']:>6}  {chips}{note}")
    if not rows:
        lines.append("(no gameweek scored for both yet)")
    lines.append("")
    if teams["gameweeks"]:
        ci = f" [{_signed(teams['lo'])}, {_signed(teams['hi'])}]" if teams["lo"] is not None else ""
        lines.append(f"Teams: shadow {_signed(teams['total'], 0)} over {teams['gameweeks']} gameweeks, "
                     f"{_signed(teams['mean'])} each{ci}")
    if players["gameweeks"]:
        ci = f" [{_signed(players['lo'])}, {_signed(players['hi'])}]" if players["lo"] is not None else ""
        lines.append(f"Players: {_signed(players['own'])}{ci} points beyond our prediction per 100% ownership "
                     f"({players['players']} players, {players['gameweeks']} gameweeks)")
    else:
        lines.append("Players: no finished gameweek with predictions and ownership yet")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="The ML manager against its shadow, which follows skilled managers")
    parser.add_argument("--live-dir", help="LIVE_DATA_DIR (default: the environment's, else data/live)")
    parser.add_argument("--season")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.live_dir:
        os.environ["LIVE_DATA_DIR"] = args.live_dir

    from config.settings import ML_MANAGER_SEASON
    from services import season_service as ss
    from services.shadow_manager import load_fork

    live_dir, season = ss.live_dir(), args.season or ML_MANAGER_SEASON
    fork = load_fork(live_dir, season)
    if fork is None:
        print(f"The shadow ML manager hasn't started in {season}")
        return 1
    first = int(fork["gameweek"])
    rows = team_rows(live_dir, season, first)
    teams = bootstrap_ci(r["difference"] for r in rows)
    teams["p_shadow_ahead"] = teams.pop("p_live_ahead")
    players = ownership_effect(player_rows(live_dir, season, first))
    if args.json:
        print(json.dumps({"fork": fork, "rows": rows, "teams": teams, "players": players}, indent=2))
    else:
        print(format_report(fork, rows, teams, players))
    return 0


if __name__ == "__main__":
    sys.exit(main())
