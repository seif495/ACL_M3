"""
Rebuild the ML manager's gameweeks from FPL's feed as it stood before each deadline.

For when the live files ($LIVE_DATA_DIR/ml_manager) are lost. Unlike manager_replay.py (past seasons,
availability from vaastav's commits), this runs the live pipeline itself, once per deadline, on an
archived copy of bootstrap-static captured before it: the Wayback Machine keeps about two a day at
https://web.archive.org/web/<YYYYMMDDhhmmss>id_/https://fantasy.premierleague.com/api/bootstrap-static/

    python -m scripts.analysis.manager_rebuild predict --captures DIR --base DIR --out DIR --gw 9
    python -m scripts.analysis.manager_rebuild plan --captures DIR --base DIR --out DIR

--captures  <YYYYMMDDhhmmss>.json files, one per deadline
--base      `pipeline.current_season --out-dir`'s files, plus fixtures.json (FPL's fixtures/) and odds/

What each gameweek may use, all of it from before its deadline (audit.json records it):
  * players, prices, news, ownership and transfers: the capture
  * matches: earlier gameweeks' that kicked off at least 3 hours before the capture
  * odds: this season's prices collected at least 45 minutes before the deadline (the live job's last
    run), also for the gameweeks projected ahead: an evening deadline's prices are collected that day,
    often after the capture
  * the model: the bundled one, refused when it was trained after the capture
The clock the pipeline sees is the capture's. The production model was also retrained weekly; those
versions are lost too, so every gameweek uses the bundled one. Fixtures are today's list, so a match
moved since then sits in its new gameweek.

--recorded FILE  what is known of the real gameweeks. A known team, {"9": {starters, bench, captain,
vice_captain (FPL element ids), chip, planned_at, reason, and where known projected_points and predicted
{element: points}}}, is entered as it was, not planned again; known transfers only, {"16": {require: [elements],
forbid: [elements]}}, hold that gameweek's plan to them.

The entries say where they come from (`rebuilt`: the capture, when this ran, and "recorded" or
"replanned"). Points are left out: the live pipeline scores them from FPL's final data.
"""
import argparse
import glob
import json
import os
import shutil
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from ml import odds as od  # noqa: E402
from ml import points_model as pm  # noqa: E402
from pipeline import current_season as cs  # noqa: E402
from pipeline import ml_manager as mm  # noqa: E402
from pipeline import predict_next_gw as pnp  # noqa: E402
from services import fpl_manager as fm  # noqa: E402
from services import model_review as mr  # noqa: E402
from services import season_service as ss  # noqa: E402

MATCH_OVER = timedelta(hours=3)
LAST_RUN = timedelta(minutes=45)       # pipeline.daily.PRE_DEADLINE_WINDOW's end


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def captures(folder):
    """{gameweek: (captured_at, bootstrap)} by the capture's own next gameweek; each must predate its deadline."""
    out = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
        at = datetime.strptime(os.path.basename(path)[:14], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        boot = read_json(path)
        event = cs.next_event(boot)
        deadline = datetime.fromisoformat(event["deadline_time"].replace("Z", "+00:00"))
        if at >= deadline:
            raise SystemExit(f"{path}: captured after GW{event['id']}'s deadline")
        out[int(event["id"])] = (at, boot)
    return out


def clock(at):
    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return at.astimezone(tz) if tz else at.replace(tzinfo=None)
    return Frozen


class ArchivedClient:
    """bootstrap() and fixtures() as they stood: no scores, and unfinished from the capture on."""

    def __init__(self, bootstrap, fixtures, at):
        self._bootstrap, self._fixtures = bootstrap, []
        for f in fixtures:
            f = dict(f)
            kickoff = f.get("kickoff_time")
            if not kickoff or datetime.fromisoformat(kickoff.replace("Z", "+00:00")) + MATCH_OVER > at:
                f.update(finished=False, finished_provisional=False, started=False, team_h_score=None,
                         team_a_score=None, stats=[], minutes=0)
            self._fixtures.append(f)

    def bootstrap(self):
        return self._bootstrap

    def fixtures(self):
        return self._fixtures

    def close(self):
        pass


def gw_dir(out, gameweek):
    return os.path.join(out, f"gw{gameweek:02d}")


def known_odds(odds, fixtures, teams, season, at):
    """`odds` without this season's prices collected after `at` (or for a match with no kickoff)."""
    kickoff = {(teams[f["team_h"]], teams[f["team_a"]]): f.get("kickoff_time") for f in fixtures}
    times = pd.Series([kickoff.get(k) for k in zip(odds["home"], odds["away"])], index=odds.index, dtype=object)
    collected = od.collected_at(pd.to_datetime(times, utc=True))
    return odds[(odds["season"] != season) | (collected <= at)].reset_index(drop=True)


def cmd_predict(args):
    at, boot = captures(args.captures)[args.gw]
    fixtures = read_json(os.path.join(args.base, "fixtures.json"))
    season = cs.season_label(boot)
    live = gw_dir(args.out, args.gw)
    os.makedirs(live, exist_ok=True)
    cs.datetime = pnp.datetime = clock(at)

    live_csv, status_csv = pnp.live_paths(live, season)
    base_csv, _ = pnp.live_paths(args.base, season)
    rows = pd.read_csv(base_csv)
    kickoff = pd.to_datetime(rows["kickoff_time"], utc=True)
    rows = rows[(rows["GW"] < args.gw) & (kickoff + MATCH_OVER <= at)]
    rows.to_csv(live_csv, index=False)
    cs.build_status(boot).to_csv(status_csv, index=False)
    event = cs.next_event(boot)
    write_json(os.path.join(live, "meta.json"), {
        "season": season, "next_gameweek": event["id"], "next_deadline": event["deadline_time"],
        "events": cs.event_summaries(boot), "files": {"season": os.path.basename(live_csv),
                                                       "status": os.path.basename(status_csv)}})

    _, model_meta = pm.load_model()
    if datetime.fromisoformat(model_meta["trained_at"]) >= at:
        raise SystemExit(f"the model was trained at {model_meta['trained_at']}, after the capture")

    odds_until = datetime.fromisoformat(event["deadline_time"].replace("Z", "+00:00")) - LAST_RUN
    os.environ["ODDS_DIR"] = os.path.join(args.base, "odds")
    teams = pnp.team_name_map(boot)
    load_extras, used = pnp.load_extras, {}

    def extras_then(*a, **k):
        extras = load_extras(*a, **k)
        extras.odds = known_odds(extras.odds, fixtures, teams, season, odds_until)
        snaps = extras.snapshots
        extras.snapshots = snaps[pd.to_datetime(snaps["captured_at"], utc=True) <= at].reset_index(drop=True)
        used["snapshot_latest"] = str(extras.snapshots["captured_at"].max())
        used["odds_matches_this_season"] = int((extras.odds["season"] == season).sum())
        return extras

    pnp.load_extras = extras_then
    summary = pnp.predict_next_gameweek(live_dir=live, client=ArchivedClient(boot, fixtures, at), fetch_odds=False)
    problems = summary["projections"].get("failed") if isinstance(summary["projections"], dict) else None
    write_json(os.path.join(live, "audit.json"), {
        "gameweek": args.gw, "deadline": event["deadline_time"], "captured_at": at.isoformat(),
        "odds_until": odds_until.isoformat(), "hours_before_deadline": round((datetime.fromisoformat(event["deadline_time"].replace("Z", "+00:00"))
                                        - at).total_seconds() / 3600, 1),
        "model_trained_at": model_meta["trained_at"], "last_match_used": summary["history_last_kickoff"],
        "last_gameweek_used": int(rows["GW"].max()), "input_coverage": summary["input_coverage"],
        "extra_inputs": summary["extra_inputs"], "projections_failed": problems, **used,
        "fixtures": sum(f.get("event") == args.gw for f in fixtures)})
    print(f"GW{args.gw}: done in {summary['seconds']}s, coverage {summary['input_coverage']}")


def recorded_entry(rec, live, season, gw, boot, fixtures, at):
    """The entry of a gameweek whose real team is known, at the capture's prices."""
    rules = fm.Rules.from_bootstrap(boot)
    entries = []
    for e in fm.load_entries(live, season):      # the gameweeks before, whose deadlines have passed
        e = fm.lock_entry(e, at)
        fm.save_entry(live, e, now=at)
        entries.append(e)
    state = fm.replay(entries, rules, season=season) if entries else fm.new_state(season, rules, gw)
    points = {int(e): v for e, v in (rec.get("predicted") or {}).items()}     # only what was recorded
    by_team = pnp.gameweek_fixtures(fixtures, gw, pnp.team_name_map(boot))
    players = {}
    for p in cs.build_status(boot).to_dict("records"):
        games = by_team.get(p["team"], [])
        players[int(p["element"])] = {
            "name": p["name"], "web_name": p["web_name"], "position": p["position"], "team": p["team"],
            "now_cost": int(p["now_cost"]), "predicted_points": points.get(int(p["element"])),
            "fixtures": [int(g["fixture_id"]) for g in games],
            "opponents": [{"team": g["opponent"], "home": bool(g["is_home"])} for g in games]}
    deadline = cs.next_event(boot)["deadline_time"]
    entry = fm.build_entry(state, gw, deadline, rec["starters"], rec["bench"], rec["captain"], rec["vice_captain"],
                           players, chip=rec.get("chip"), rules=rules, reason=rec["reason"], now=at)
    entry.update(season=season, planned_at=rec["planned_at"], projected_points=rec.get("projected_points"))
    errors = fm.validate_entry(state, entry, rules, {e: p["now_cost"] for e, p in players.items()})
    if errors:
        raise SystemExit(f"GW{gw}'s recorded team breaks the rules: {errors}")
    return entry


def with_known_moves(rec):
    """The planner, held to what is known of a gameweek: players it had (`require`) or didn't have
    (`forbid`) after its transfers. The chip stays the unconstrained plan's choice."""
    from services import fpl_manager_planner as planner

    def plan(current, projections, rules, gw, chips, **kwargs):
        free = planner.plan(current, projections, rules, gw, chips, **kwargs)
        squad = {int(p["element"]) for p in free["squad"]}
        require, forbid = set(rec.get("require") or []), set(rec.get("forbid") or [])
        if require <= squad and not forbid & squad:
            return free
        return planner.plan_with(current, projections, rules, gw, chips, chip=free["chip"], require=require,
                                 forbid=forbid, **kwargs)
    return plan


def cmd_plan(args):
    """Play the gameweeks in order with pipeline.ml_manager.run, each at its capture's time."""
    caps = captures(args.captures)
    recorded = read_json(args.recorded) if args.recorded else {}
    fixtures = read_json(os.path.join(args.base, "fixtures.json"))
    gws = sorted(caps)
    if gws != list(range(gws[0], gws[-1] + 1)):
        raise SystemExit(f"captures aren't consecutive gameweeks: {gws}")
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    plans = os.path.join(args.out, "entries")
    shutil.rmtree(plans, ignore_errors=True)
    for gw in gws:
        at, boot = caps[gw]
        live = gw_dir(args.out, gw)
        season = cs.season_label(boot)
        client = ArchivedClient(boot, fixtures, at)
        folder = os.path.join(live, fm.MANAGER_DIR)
        shutil.rmtree(folder, ignore_errors=True)
        if os.path.isdir(plans):
            shutil.copytree(plans, folder)
        source = "replanned"
        known = recorded.get(str(gw)) or {}
        if "starters" in known:
            entry = recorded_entry(recorded[str(gw)], live, season, gw, boot, fixtures, at)
            fm.save_entry(live, entry, now=at)
            source = "recorded"
        elif gw == gws[0]:
            preds = pd.read_csv(os.path.join(live, pnp.OUTPUT_NAME))
            by_team = pnp.gameweek_fixtures(fixtures, gw, pnp.team_name_map(boot))
            opponents = {t: [{"team": e["opponent"], "home": bool(e["is_home"])} for e in es]
                         for t, es in by_team.items()}
            # The manager's first squad has no one-week bonus for forwards at home (as in manager_replay)
            selection, details = ss.predicted_selection(preds.to_dict("records"), opponents, home_correction=False)
            deadline = cs.next_event(boot)["deadline_time"]
            pick = mr.build_picks(selection, details, season, gw, deadline,
                                  {t: [int(e["fixture_id"]) for e in es] for t, es in by_team.items()},
                                  archived_at=at.isoformat(), model=pm.MODEL_VERSION)
            entry = fm.start_entry_from_pick(pick, now=at, rules=fm.Rules.from_bootstrap(boot), start_gameweek=gw)
            entry["season"] = season
            fm.save_entry(live, entry, now=at)
            summary = {"start": True}
        else:
            # Never score here: the live pipeline does that from FPL's final points
            fm.ready_to_score = lambda event: False
            summary = mm.run(live, client=client, now=at, season=season, start_gameweek=gws[0],
                             planner=with_known_moves(known) if known else None,
                             league_rank=lambda *a, **k: None)
            if (summary.get("plan") or {}).get("status") != "planned" or summary["check"]["problems"]:
                raise SystemExit(f"GW{gw}: {json.dumps(summary, default=str)}")
        entry = fm.load_entry(live, season, gw)
        entry["rebuilt"] = {"source": source, "captured_at": at.isoformat(), "rebuilt_at": stamp}
        fm.save_entry(live, entry, now=at)
        shutil.rmtree(plans, ignore_errors=True)
        shutil.copytree(folder, plans)
        cap = next((p["name"] for p in entry["squad"] if p.get("captain")), None)
        moves = ", ".join(f"{t['out']['name']} -> {t['in']['name']}" for t in entry.get("transfers") or [])
        bench = ", ".join(p.get("web_name") or p["name"] for p in entry["squad"] if p["role"] == "bench")
        print(f"GW{gw} ({source}): bank {entry['bank_after']}, projected {entry['projected_points']}, bench {bench}; captain {cap}, chip {entry.get('chip')}, moves: {moves or 'none'}", flush=True)
    last = fm.load_entry(os.path.join(args.out, "gw%02d" % gws[-1]), season, gws[-1])
    fm.save_entry(os.path.join(args.out, "gw%02d" % gws[-1]), fm.lock_entry(last), now=None)
    shutil.rmtree(plans)
    shutil.copytree(folder, plans)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("predict", cmd_predict), ("plan", cmd_plan)):
        s = sub.add_parser(name)
        for opt in ("--captures", "--base", "--out"):
            s.add_argument(opt, required=True)
        if name == "predict":
            s.add_argument("--gw", type=int, required=True)
        else:
            s.add_argument("--recorded", default=None)
        s.set_defaults(fn=fn)
    args = p.parse_args(argv)
    args.fn(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
