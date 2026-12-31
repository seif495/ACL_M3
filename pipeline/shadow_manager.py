"""
BETA: the shadow ML manager, which may be merged into the original ML manager later if it keeps
scoring more. It is a second FPL team that plans exactly like the ML manager
(pipeline/ml_manager.py: same projections, planner, rules and armband), except that every projection
gets a bonus for how many skilled managers owned the player at the last deadline
(pipeline/skilled_managers.py). It exists to find out on new gameweeks whether that helps, and never
touches the ML manager's own files. The site shows it as the Team of the Week's "Shadow manager" tab,
marked beta (services/shadow_manager.py).

    python -m pipeline.shadow_manager [--live-dir data/live]

Everything lives in LIVE_DATA_DIR/shadow_manager/, laid out like LIVE_DATA_DIR so the ML manager's
own steps run on it unchanged:
  fork.json                      the first gameweek of its own, and the bonus, fixed for the season
  projections.csv                the ML manager's projections plus the bonus
  ml_manager/<season>/gwNN.json  its gameweeks; those before the fork are copies of the ML manager's,
                                 so both start level: same squad, bank, free transfers and chips

Its entries keep the model's own predictions as the points it shows, so they compare with the ML
manager's; the bonus only steers the decisions. Each player also carries `skilled_share`, the share of
the panel owning him.

The bonus is STRENGTH points per 100% ownership, on every projected gameweek, faded out for players
projected under 2 points (a flagged or blank player gets none). The chip rules see it too, so a chip
can be played in another gameweek than the ML manager's. It is the setting that did best in
the replays of 2026-12-31 and must not be tuned while the comparison runs.

pipeline.daily runs it last, after the ML manager and the site's reload. Without a panel for the
season it does nothing. Never raises. `python -m scripts.analysis.skilled_ledger` compares the two.
"""
import argparse
import json
import logging
import os
import shutil
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from config.settings import ML_MANAGER_SEASON, ML_MANAGER_START_GW
from pipeline import ml_manager as mm
from pipeline import skilled_managers as sm
from pipeline.current_season import LIVE_DATA_DIR
from services import fpl_manager as fm
from services.shadow_manager import FORK_FILE, load_fork, shadow_dir

logger = logging.getLogger(__name__)

STRENGTH = 2.0             # points per 100% ownership
FULL_BONUS_POINTS = 2.0    # projected points from which a player gets the whole bonus


def add_ownership(projections: pd.DataFrame, ownership: Dict[int, float], strength: float = STRENGTH) -> pd.DataFrame:
    """The projections with the skilled managers' bonus (a copy)."""
    out = projections.copy()
    points = pd.to_numeric(out["predicted_points"], errors="coerce").fillna(0.0)
    share = out["element"].map(ownership).fillna(0.0).astype(float)
    out["predicted_points"] = points + strength * share * np.clip(points / FULL_BONUS_POINTS, 0.0, 1.0)
    return out


def _fork(live_dir: str, season: str, gameweek: int, now: datetime) -> Dict[str, Any]:
    """Start the shadow from the ML manager's team, once: copies of its locked and scored gameweeks."""
    fork = load_fork(live_dir, season)
    if fork:
        return fork
    entries = [e for e in fm.load_entries(live_dir, season) if e.get("status") != fm.PLANNED]
    if not entries or int(entries[-1]["gameweek"]) != gameweek - 1:
        raise RuntimeError(f"the ML manager's GW{gameweek - 1} isn't locked yet")
    target = fm.season_dir(shadow_dir(live_dir), season)
    os.makedirs(target, exist_ok=True)
    for e in entries:
        shutil.copyfile(fm.entry_path(live_dir, season, e["gameweek"]),
                        os.path.join(target, fm.entry_name(e["gameweek"])))
    fork = {"season": season, "gameweek": gameweek, "strength": STRENGTH, "started_at": now.isoformat()}
    fm.write_json(os.path.join(shadow_dir(live_dir), FORK_FILE), fork)      # last: it marks the copy complete
    return fork


def as_shown(entry: Dict[str, Any], projections: pd.DataFrame, ownership: Dict[int, float]) -> Dict[str, Any]:
    """The planner's entry with the bonus taken back out of the points it shows (a copy): each
    player's prediction is the model's own again, and the gameweek's total is summed from those. The
    later gameweeks' totals are dropped, since they can't be separated from the bonus."""
    gw = int(entry["gameweek"])
    rows = projections[projections["gameweek"] == gw]
    points = {int(e): float(p) for e, p in zip(rows["element"], rows["predicted_points"]) if pd.notna(p)}
    squad = []
    for p in entry["squad"]:
        element = int(p["element"])
        squad.append({**p, "predicted_points": round(points[element], 2) if element in points else None,
                      "skilled_share": round(ownership.get(element, 0.0), 4) if ownership else None})
    extra = 2 if entry.get("chip") == fm.TRIPLE_CAPTAIN else 1
    total = sum((p["predicted_points"] or 0.0) * (1 + extra * bool(p.get("captain"))) for p in squad
                if p["role"] == "starter" or entry.get("chip") == fm.BBOOST)
    projected = round(total - int(entry.get("hit_cost") or 0), 2)
    reason = entry.get("reason")
    if reason and ownership:
        reason = f"{reason.rstrip(' .')}. These points include the bonus for players skilled managers own."
    return {**entry, "squad": squad, "projected_points": projected, "reason": reason,
            "horizon": [{**h, "projected": projected} for h in entry.get("horizon") or [] if h["gameweek"] == gw]}


def _write_projections(live_dir: str, season: str, projections: pd.DataFrame, gameweek: int,
                       ownership: Dict[int, float], strength: float) -> Dict[str, Any]:
    """shadow_manager/projections.csv for the next gameweek, and what the bonus was based on."""
    path = os.path.join(shadow_dir(live_dir), mm.PROJECTIONS_NAME)
    add_ownership(projections, ownership, strength).to_csv(f"{path}.tmp", index=False)
    os.replace(f"{path}.tmp", path)
    return {"ownership_gameweek": gameweek - 1 if ownership else None, "strength": strength if ownership else 0.0,
            "teams": sm.load_gameweek(live_dir, season, gameweek - 1).get("teams_counted") if ownership else None}


def _no_rank(*args: Any, **kwargs: Any) -> None:
    """The shadow isn't ranked in FPL's league: that takes requests and answers nothing here."""


def run(live_dir: str = LIVE_DATA_DIR, client=None, now: Optional[datetime] = None,
        season: str = ML_MANAGER_SEASON, start_gameweek: int = ML_MANAGER_START_GW,
        fpl_context=None, planner=None) -> Dict[str, Any]:
    """Collect the panel's teams, then one pass of the shadow's cycle. Never raises."""
    now = now or datetime.now(timezone.utc)
    if not sm.load_panel(live_dir, season):
        return {"status": f"skipped: no panel for {season}"}
    meta = mm._read_json(os.path.join(live_dir, "meta.json"))
    if meta.get("season") != season:
        return {"status": f"skipped: the live season is {meta.get('season')}"}
    summary: Dict[str, Any] = {"season": season, "skilled_managers": sm.run(live_dir, client, now, season)}
    try:
        folder = shadow_dir(live_dir)
        prices = mm._prices(mm._status_frame(live_dir, meta))
        try:
            rules, opponents_for = (fpl_context or mm._fpl_context)(client)
        except Exception:  # noqa: BLE001
            logger.exception("Couldn't read FPL's rules; using the saved ones")
            rules, opponents_for = fm.load_rules(live_dir, season), None

        gw, deadline = meta.get("next_gameweek"), meta.get("next_deadline")
        ahead = gw is not None and bool(deadline) and not mm._passed(deadline, now)
        fork = load_fork(live_dir, season)
        if fork is None:
            if not ahead:
                return {**summary, "status": "skipped: no deadline ahead to start from"}
            fork = _fork(live_dir, season, int(gw), now)
        summary["fork"] = fork["gameweek"]
        summary["lock"] = mm._lock_and_roll_over(folder, season, rules, mm._deadlines(meta), prices, now)
        summary["score"] = mm._score(folder, season, rules, start_gameweek, now, _no_rank)
        if ahead:
            projections = pd.read_csv(os.path.join(live_dir, mm.PROJECTIONS_NAME))
            ownership = sm.ownership(live_dir, season, int(gw) - 1)
            basis = _write_projections(live_dir, season, projections, int(gw), ownership, float(fork["strength"]))
            if planner is None:
                from services.fpl_manager_planner import plan as planner

            def plan(*args: Any, **kwargs: Any) -> Dict[str, Any]:
                entry = planner(*args, home_forwards=True, **kwargs)
                return {**as_shown(entry, projections, ownership), "skilled_managers": basis}

            summary["plan"] = {**mm._plan_next(folder, season, rules, meta, prices, opponents_for, start_gameweek,
                                               now, plan), **basis}
        state = fm.rebuild_state(folder, season, rules)
        summary["state"] = {k: state.get(k) for k in ("gameweek", "bank", "free_transfers", "totals", "problems")}
    except Exception as exc:  # noqa: BLE001 - an experiment mustn't break the daily job
        logger.exception("The shadow ML manager failed")
        summary["status"] = f"failed: {exc}"[:300]
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the shadow ML manager's gameweek cycle")
    parser.add_argument("--live-dir", default=LIVE_DATA_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    print(json.dumps(run(args.live_dir), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
