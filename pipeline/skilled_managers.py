"""
What skilled FPL managers own: the teams of a fixed panel of managers with a good record, read from
FPL's public API after each deadline. The shadow ML manager (pipeline/shadow_manager.py) plans with it.

    python -m pipeline.skilled_managers [--live-dir data/live]
    python -m pipeline.skilled_managers --build-panel [--early 6000] [--any 3500]

Panel: LIVE_DATA_DIR/skilled_managers/<season>/panel.json, team IDs only (IDs change every season).
`--build-panel` draws team IDs at random and keeps the managers with MIN_FINISHES finishes in the
top TOP_RANK in the LAST_SEASONS seasons before this one. This season's results are never looked at,
so the panel isn't chosen with hindsight.

Each run saves gwNN.json for the gameweeks whose deadline has passed and which aren't saved yet
(newest first, at most MAX_GAMEWEEKS): the share of the panel owning and captaining each player, and
the teams themselves. Free-hit teams are left out of the shares, since they last one gameweek. A
gameweek is saved only when MIN_TEAMS of the panel's teams came back (FPL publishes them some time
after the deadline); otherwise the next run tries again. Teams of past gameweeks stay available until
FPL resets the game in the summer. Never raises.
"""
import argparse
import json
import logging
import os
import random
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional

from config.settings import ML_MANAGER_SEASON
from pipeline.current_season import LIVE_DATA_DIR
from pipeline.fpl_api import FPLApiError, FPLClient
from services.fpl_manager import FREEHIT, deadline_passed, entry_name, write_json

logger = logging.getLogger(__name__)

PANEL_DIR = "skilled_managers"
PANEL_FILE = "panel.json"
TOP_RANK, MIN_FINISHES, LAST_SEASONS = 100_000, 2, 5
MAX_GAMEWEEKS = 2          # per run: a missed one is caught up without a burst of requests
MIN_TEAMS = 0.8            # share of the panel's teams a gameweek needs
MAX_FAILURES = 0.05        # give up (FPL is updating or down) once this share of requests failed


def _dir(live_dir: str, season: str) -> str:
    return os.path.join(live_dir, PANEL_DIR, season)


def _read(path: str) -> Dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def load_panel(live_dir: str, season: str) -> List[int]:
    return [int(i) for i in _read(os.path.join(_dir(live_dir, season), PANEL_FILE)).get("managers") or []]


def load_gameweek(live_dir: str, season: str, gameweek: int) -> Dict[str, Any]:
    return _read(os.path.join(_dir(live_dir, season), entry_name(gameweek)))


def ownership(live_dir: str, season: str, gameweek: int) -> Dict[int, float]:
    """{element: share of the panel owning him} at a gameweek's deadline; empty when not saved."""
    shares = load_gameweek(live_dir, season, gameweek).get("ownership") or {}
    return {int(e): float(s) for e, s in shares.items()}


# ------------------------------------------------------------------ collecting

def _get_all(client: FPLClient, paths: Iterable[str]) -> List[Optional[Any]]:
    """Every path's answer, None for a 404, a few at a time. Raises FPLApiError when too many fail."""
    paths = list(paths)
    limit = max(5, MAX_FAILURES * len(paths))
    failed, lock = [], threading.Lock()

    def fetch(path: str) -> Optional[Any]:
        if len(failed) > limit:
            return None
        time.sleep(client.delay)
        try:
            return client.get(path)
        except FPLApiError as exc:
            if "HTTP 404" not in str(exc):
                with lock:
                    failed.append(str(exc))
            return None

    with ThreadPoolExecutor(max_workers=client.workers) as pool:
        out = list(pool.map(fetch, paths))
    if len(failed) > limit:
        raise FPLApiError(f"{len(failed)} of {len(paths)} requests failed, e.g. {failed[0]}")
    return out


def team_row(manager: int, picks: Dict[str, Any]) -> Dict[str, Any]:
    """One manager's team from entry/{id}/event/{gw}/picks/."""
    rows = picks.get("picks") or []
    return {"id": int(manager), "chip": picks.get("active_chip"),
            "players": [int(p["element"]) for p in rows],
            "captain": next((int(p["element"]) for p in rows if p.get("is_captain")), None)}


def summarise(season: str, gameweek: int, teams: List[Dict[str, Any]], panel_size: int,
              collected_at: str) -> Dict[str, Any]:
    """gwNN.json: ownership and captaincy as shares of the teams not on a free hit."""
    kept = [t for t in teams if t["chip"] != FREEHIT]
    n = max(1, len(kept))
    owned = Counter(e for t in kept for e in set(t["players"]))
    captains = Counter(t["captain"] for t in kept if t["captain"] is not None)
    share = lambda counts: {str(e): round(c / n, 4) for e, c in counts.most_common()}  # noqa: E731
    return {"season": season, "gameweek": int(gameweek), "collected_at": collected_at, "panel": panel_size,
            "teams_collected": len(teams), "teams_counted": len(kept),
            "chips": dict(Counter(t["chip"] for t in teams if t["chip"])),
            "ownership": share(owned), "captaincy": share(captains), "teams": teams}


def collect(client: FPLClient, panel: List[int], season: str, gameweek: int, now: datetime) -> Dict[str, Any]:
    answers = _get_all(client, (f"/entry/{i}/event/{int(gameweek)}/picks/" for i in panel))
    teams = [team_row(i, a) for i, a in zip(panel, answers) if a and a.get("picks")]
    if len(teams) < MIN_TEAMS * len(panel):
        raise FPLApiError(f"only {len(teams)} of {len(panel)} teams are out")
    return summarise(season, gameweek, teams, len(panel), now.isoformat())


def run(live_dir: str = LIVE_DATA_DIR, client: Optional[FPLClient] = None, now: Optional[datetime] = None,
        season: str = ML_MANAGER_SEASON) -> Dict[str, Any]:
    """Save the panel's teams for the latest gameweeks not saved yet. Never raises."""
    now = now or datetime.now(timezone.utc)
    panel = load_panel(live_dir, season)
    if not panel:
        return {"status": f"skipped: no panel for {season}"}
    meta = _read(os.path.join(live_dir, "meta.json"))
    if meta.get("season") != season:
        return {"status": f"skipped: the live season is {meta.get('season')}"}
    passed = [int(e["id"]) for e in meta.get("events") or []
              if deadline_passed({"deadline": e.get("deadline_time")}, now)]
    missing = [g for g in sorted(passed, reverse=True) if not load_gameweek(live_dir, season, g).get("ownership")]
    summary: Dict[str, Any] = {"status": "ok", "saved": [], "failed": {}}
    own = client is None
    client = client or FPLClient(max_retries=3)
    try:
        for gw in missing[:MAX_GAMEWEEKS]:
            try:
                write_json(os.path.join(_dir(live_dir, season), entry_name(gw)),
                           collect(client, panel, season, gw, now))
                summary["saved"].append(gw)
            except Exception as exc:  # noqa: BLE001 - the next run tries again
                logger.warning("Skilled managers' GW%s teams not saved: %s", gw, exc)
                summary["failed"][gw] = str(exc)[:200]
    finally:
        if own:
            client.close()
    return summary


# ------------------------------------------------------------------ the panel

def previous_seasons(season: str, n: int = LAST_SEASONS) -> List[str]:
    """The n seasons before `season` as FPL's history names them ("2025/26")."""
    first = int(season[:4])
    return [f"{y}/{(y + 1) % 100:02d}" for y in range(first - n, first)]


def is_skilled(past: Iterable[Dict[str, Any]], season: str) -> bool:
    """Whether a manager's past seasons (entry/{id}/history/ `past`) make the panel."""
    names = set(previous_seasons(season))
    good = sum(p.get("season_name") in names and 0 < int(p.get("rank") or 0) <= TOP_RANK for p in past)
    return good >= MIN_FINISHES


def build_panel(client: FPLClient, season: str, early: int, anywhere: int, total_managers: int,
                seed: int = 7, sample: Optional[Callable[[range, int], List[int]]] = None) -> Dict[str, Any]:
    """Draw managers by ID only (`early` among the first 400,000 sign-ups, where keen managers are)."""
    sample = sample or random.Random(seed).sample
    split = min(400_000, total_managers)
    ids = sample(range(1, split), early) + (sample(range(split, total_managers), anywhere) if anywhere else [])
    histories = _get_all(client, (f"/entry/{i}/history/" for i in ids))
    managers = sorted(i for i, h in zip(ids, histories) if h and is_skilled(h.get("past") or [], season))
    return {"season": season, "managers": managers, "sampled": len(ids), "seed": seed,
            "rule": f"at least {MIN_FINISHES} top-{TOP_RANK:,} finishes in the {LAST_SEASONS} seasons before {season}"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Skilled FPL managers' teams after each deadline")
    parser.add_argument("--live-dir", default=LIVE_DATA_DIR)
    parser.add_argument("--build-panel", action="store_true", help="Draw this season's panel (once a season)")
    parser.add_argument("--early", type=int, default=6000)
    parser.add_argument("--any", type=int, default=3500, dest="anywhere")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.build_panel:
        path = os.path.join(_dir(args.live_dir, ML_MANAGER_SEASON), PANEL_FILE)
        if os.path.exists(path):
            print(f"{path} exists; the panel stays the same all season")
            return 1
        with FPLClient(max_retries=3) as client:
            total = int(client.bootstrap().get("total_players") or 0)
            panel = build_panel(client, ML_MANAGER_SEASON, args.early, args.anywhere, total)
        write_json(path, panel)
        print(f"{len(panel['managers'])} managers from {panel['sampled']} -> {path}")
        return 0
    print(json.dumps(run(args.live_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
