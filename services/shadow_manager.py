"""
The shadow ML manager's page data (`GET /api/ml-manager/shadow`).

BETA. The shadow manager is a second FPL team that plays like the ML manager but also follows what
skilled FPL managers own (pipeline/shadow_manager.py). It runs beside the ML manager from the
gameweek in fork.json, to find out on new gameweeks whether that scores more. If it does, the
ownership bonus may be merged into the original ML manager later and this one retired.

The view is fpl_manager.get_manager_view over the shadow's own folder, showing only the gameweeks it
planned itself (the earlier ones are copies of the ML manager's), plus `shadow`: when it started, what
it is based on, and both teams' points since then.
"""
import os
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from config.settings import CURRENT_SEASON
from services import fpl_manager as fm
from services import season_service as ss

SHADOW_DIR = "shadow_manager"
FORK_FILE = "fork.json"


def shadow_dir(live_dir: str) -> str:
    return os.path.join(live_dir, SHADOW_DIR)


def load_fork(live_dir: str, season: str) -> Optional[Dict[str, Any]]:
    """{season, gameweek (the first of its own), strength, started_at}, or None before it starts."""
    fork = fm._read_json(os.path.join(shadow_dir(live_dir), FORK_FILE)) or {}
    return fork if fork.get("season") == season else None


def scored_pairs(live_dir: str, season: str, first: int) -> List[Dict[str, Any]]:
    """The gameweeks from `first` on that both managers have scored: {gameweek, ml_manager, shadow}
    entries, in order."""
    ours, shadow = ({int(e["gameweek"]): e for e in fm._cached_entries(d, season)}
                    for d in (live_dir, shadow_dir(live_dir)))
    return [{"gameweek": gw, "ml_manager": ours[gw], "shadow": shadow[gw]} for gw in sorted(set(ours) & set(shadow))
            if gw >= first and all(e.get("status") == fm.SCORED and e.get("result") for e in (ours[gw], shadow[gw]))]


def get_shadow_view(season: str = CURRENT_SEASON, photo_for: Optional[ss.PhotoFn] = None,
                    now: Optional[datetime] = None,
                    live: Optional[Callable[[int], Optional[Dict[str, Any]]]] = None,
                    gameweek: Optional[int] = None) -> Dict[str, Any]:
    """The ML manager's payload for the shadow, plus `shadow`. NotFoundError until it has a team."""
    live_dir = ss.live_dir()
    fork = load_fork(live_dir, season)
    if fork is None:
        raise ss.NotFoundError("The shadow manager hasn't started yet")
    first = int(fork["gameweek"])
    view = fm.get_manager_view(season, photo_for=photo_for, now=now, live=live, gameweek=gameweek,
                               folder=shadow_dir(live_dir), since=first)
    rows = [{"gameweek": p["gameweek"], "ml_manager": int(p["ml_manager"]["result"]["points"]),
             "shadow": int(p["shadow"]["result"]["points"])} for p in scored_pairs(live_dir, season, first)]
    ours, theirs = sum(r["ml_manager"] for r in rows), sum(r["shadow"] for r in rows)
    basis = view["current"].get("skilled_managers") or {}
    view["shadow"] = {
        "beta": True, "since": first,
        "managers": basis.get("teams"), "ownership_gameweek": basis.get("ownership_gameweek"),
        "versus": {"gameweeks": rows, "ml_manager": ours, "shadow": theirs, "difference": theirs - ours},
    }
    return view
