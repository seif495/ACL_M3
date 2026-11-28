"""
Experiment: open-weight "decision models" (Ollama's tev1 and nimble) making the ML manager's choices.

tev1 (4B, Together AI) and nimble (9B, Bespoke Labs) are classifiers served by Ollama 0.35+ at
/v1/systemone: given a `state` (text or JSON) and named questions with a fixed set of answers, they
return a probability per answer. No reasoning step and no free text, so they can make the choices that
have a fixed set of answers, not propose transfers. tev1 reads about 2,000 tokens, so states are kept
compact (the same states go to nimble, for a fair comparison).

  chips   the weekly chip choice on chip_policy's collect logs (every season, off-path): each week the
          model picks none / free hit / bench boost / triple captain from what each held chip would gain
          this gameweek, the best later gameweek already visible and the weeks left; the wildcard stays
          with the planner's rule (the split that worked for the DP). Compared with the planner's rule,
          chip_policy's DP (fitted on the other seasons) and the hindsight oracle, all on realized gains.
          --info priced adds what keeping each chip is worth by the planner's own thresholds and the net.
  menu    a season replay where the model picks one of the planner's options each gameweek (the plan,
          no hit, roll the transfer, or a chip's plan), from a table of their numbers; the planner's
          armband; scored against the planner alone.

    python -m scripts.analysis.decision_models chips --model tev1 .cache/llm_manager/chiplog_*.json
    python -m scripts.analysis.decision_models menu --model nimble --proj .cache/llm_manager/art/proj_2025-26 \
        --default .cache/llm_manager/chiplog_2025-26.json --out dm_menu_nimble_2025-26.json

Answers are cached by (model, state, questions) in --cache, so a rerun costs nothing. Runs locally (CPU
inference, about 4.5 GB for tev1 and 9.5 GB for nimble); no API tokens.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import httpx

from scripts.analysis import chip_policy as cp
from scripts.analysis import manager_replay as rp
from services import fpl_manager_planner as planner

URL = "http://localhost:11434/v1/systemone"
MODELS = {"tev1": "tev1:4b", "tev1:4b": "tev1:4b", "nimble": "nimble"}   # the names `ollama pull` registers
CHIP_TEXT = {"freehit": "Play the Free hit now: a one-week squad of the best players, then the old squad returns",
             "bboost": "Play the Bench boost now: the four substitutes score too",
             "3xc": "Play the Triple captain now: the captain scores three times",
             "wildcard": "Play the Wildcard now: rebuild the squad permanently"}
TIMING_NOTE = ("Gains are expected extra points from playing the chip this gameweek. Each chip can be played once "
               "before its window ends and then it is gone; one chip a gameweek. Double gameweeks, where gains are "
               "bigger, mostly come later in the season and show only three gameweeks ahead. A chip not played by "
               "the end of its window is lost.")


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


class DecisionModelError(Exception):
    pass


class SystemOne:
    """Ollama's /v1/systemone, cached by (model, state, questions)."""

    def __init__(self, model: str, cache_path: str, url: str = URL, keep_alive: str = "30m", timeout: float = 900):
        self.model = MODELS.get(model, model)
        self.url, self.keep_alive, self.timeout, self.cache_path = url, keep_alive, timeout, cache_path
        self.cache: Dict[str, Any] = {}
        if cache_path != os.devnull and os.path.isfile(cache_path):
            try:
                with open(cache_path, encoding="utf-8") as f:
                    self.cache = json.load(f)
            except (OSError, ValueError):
                self.cache = {}
        self.calls = 0
        self.seconds = 0.0

    def ask(self, state: Any, questions: Dict[str, Any]) -> Dict[str, Any]:
        key = hashlib.sha256(json.dumps([self.model, state, questions], sort_keys=True).encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        body = {"model": self.model, "state": state, "questions": questions, "keep_alive": self.keep_alive}
        t0 = time.perf_counter()
        try:
            r = httpx.post(self.url, json=body, timeout=self.timeout)
        except httpx.HTTPError as exc:
            raise DecisionModelError(f"no answer from {self.url}: {exc}") from exc
        if r.status_code >= 400:
            raise DecisionModelError(f"{r.status_code}: {r.text[:300]}")
        data = r.json()
        self.calls += 1
        self.seconds += time.perf_counter() - t0
        answers = data.get("answers") or {}
        self.cache[key] = {"answers": answers, "usage": data.get("usage")}
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(self.cache, f)
        return self.cache[key]


# ----------------------------------------------------------------------------- the chip choice

def chip_state(gw: int, held: Sequence[str], row: Dict[str, Any], among: Sequence[str],
               priced: bool = False) -> Dict[str, Any]:
    """What the model sees for this gameweek's chip choice: rounded numbers only, in a few hundred tokens."""
    chips = row["chips"]
    end = cp.HALVES[cp.half_of(gw)][1]
    state: Dict[str, Any] = {
        "gameweek": gw, "window_ends_gameweek": end, "gameweeks_left_in_window": end - gw + 1,
        "chips_still_to_play_in_window": len(held),
        "note": TIMING_NOTE, "chips": {}}
    for c in among:
        if c not in held or c not in chips:
            continue
        v = chips[c]
        item: Dict[str, Any] = {"extra_points_this_gameweek": round(float(v["rule_gain"]), 1)}
        if c in ("3xc", "bboost") and v.get("later") is not None:
            item["best_later_visible_gameweek"] = round(float(v["later"]), 1)
            item["this_gameweek_measure"] = round(float(v["now0"]), 1)
        if c == "3xc" and v.get("double"):
            item["captain_plays_twice_this_gameweek"] = True
        if priced:
            keep = {"3xc": planner.TRIPLE_CAPTAIN_DOUBLE_MIN_POINTS if v.get("double") else planner.TRIPLE_CAPTAIN_MIN_POINTS,
                    "bboost": planner.BENCH_BOOST_MIN_POINTS, "freehit": planner.FREE_HIT_MIN_GAIN}[c]
            if c in ("3xc", "bboost") and v.get("later") is not None:
                keep = max(keep, float(v["later"]))
            item["worth_keeping_for_later"] = round(keep, 1)
            item["net_if_played_now"] = round(float(v["rule_gain"]) - keep, 1)
        state["chips"][c] = item
    return state


def chip_questions(state: Dict[str, Any]) -> Dict[str, Any]:
    criteria = {"none": "Keep every chip for a better gameweek later"}
    for c in state["chips"]:
        criteria[c] = CHIP_TEXT[c]
    return {"chip": {"type": "choice", "instructions": "Which chip should be played this gameweek, if any?",
                     "criteria": criteria}}


class ChipChooser:
    """simulate()'s chooser: the planner's rule for the wildcard, the decision model for the others."""

    def __init__(self, client: SystemOne, among: Sequence[str] = ("freehit", "bboost", "3xc"), priced: bool = False):
        self.client, self.among, self.priced = client, tuple(among), priced
        self.records: List[Dict[str, Any]] = []

    def __call__(self, gw: int, held: Sequence[str], row: Dict[str, Any]) -> Optional[str]:
        others = [c for c in held if c not in self.among]
        if others:
            pick = cp.rule_choice(gw, held, row["chips"], among=others)
            if pick:
                return pick
        state = chip_state(gw, held, row, self.among, self.priced)
        live = [c for c, v in state["chips"].items() if v["extra_points_this_gameweek"] > 0]
        if not live:
            return None
        state["chips"] = {c: state["chips"][c] for c in live}
        try:
            ans = self.client.ask(state, chip_questions(state))["answers"].get("chip") or {}
        except DecisionModelError as exc:
            self.records.append({"gameweek": gw, "error": str(exc)})
            log(f"    GW{gw}: {exc}")
            return None
        choice = ans.get("choice")
        self.records.append({"gameweek": gw, "held": list(held), "choice": choice,
                             "probabilities": ans.get("probabilities"), "confidence": ans.get("confidence")})
        return choice if choice in live else None


def _hybrid_dp(policy: cp.DPPolicy, among: Sequence[str]):
    def choose(gw, held, row):
        others = [c for c in held if c not in among]
        if others:
            pick = cp.rule_choice(gw, held, row["chips"], among=others)
            if pick:
                return pick
        return policy.choose(gw, held, {c: v["gain"] for c, v in row["chips"].items()})
    return choose


def cmd_chips(args) -> None:
    logs = []
    for path in args.logs:
        with open(path, encoding="utf-8") as f:
            logs.append(json.load(f))
    among = tuple(c for c in planner.CHIPS if c in args.chips.split(","))
    client = SystemOne(args.model, args.cache)
    t0 = time.time()
    rows, tot = [], {"rule": 0, "dp": 0, "model": 0}
    print(f"{'season':8s} {'rule':>6s} {'dp':>6s} {args.model:>8s}   (realized chip points over each one's horizon; "
          f"off-path; the wildcard by the planner's rule; info {'priced' if args.priced else 'raw'})")
    for i, lg in enumerate(logs):
        policy = cp.DPPolicy([x for j, x in enumerate(logs) if j != i], chips=among)
        rule = cp.simulate(lg, lambda gw, held, row: cp.rule_choice(gw, held, row["chips"]))
        dp = cp.simulate(lg, _hybrid_dp(policy, among))
        chooser = ChipChooser(client, among, args.priced)
        model = cp.simulate(lg, chooser)
        for k, v in (("rule", rule), ("dp", dp), ("model", model)):
            tot[k] += v["real_h"]
        print(f"{lg['season']:8s} {rule['real_h']:6d} {dp['real_h']:6d} {model['real_h']:8d}")
        print(f"   rule  {rule['picks']}\n   dp    {dp['picks']}\n   model {model['picks']}")
        errors = [r for r in chooser.records if "error" in r]
        if errors:
            print(f"   {len(errors)} unanswered gameweeks (counted as no chip): {errors[0]['error'][:120]}")
        rows.append({"season": lg["season"], "rule": rule, "dp": dp, "model": model, "records": chooser.records})
    print(f"{'total':8s} {tot['rule']:6d} {tot['dp']:6d} {tot['model']:8d}")
    log(f"{client.calls} new calls, {client.seconds:.0f}s of inference ({client.seconds / max(1, client.calls):.1f}s a call), "
        f"{time.time() - t0:.0f}s in all")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"model": args.model, "priced": args.priced, "among": list(among), "seasons": rows,
                       "totals": tot}, f, indent=1, default=str)


# ----------------------------------------------------------------------------- the menu

def menu_state(gw: int, current: Dict[str, Any], chips: Dict[str, Any], options: Dict[str, planner.PlanOption],
               letters: Dict[str, str], recommended: str, values: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    base = options["plan"]
    table = {}
    for letter, key in letters.items():
        o = options[key]
        e = o.entry
        item = {"chip": e["chip"] or "none", "transfers": int(e["transfers_made"]), "hits": int(e["hits"]),
                "points_this_gameweek": round(float(e["projected_points"]), 1),
                "four_week_value_vs_A": round(float(o.objective - base.objective), 1),
                "optimiser_recommends": key == recommended}
        if key in values:
            item["chip_net_after_value_kept"] = round(float(values[key]["net"]), 1)
        table[letter] = item
    return {"gameweek": gw, "free_transfers": int(current["free_transfers"]),
            "chips_held_window_end": {c: e for c, e in chips.items()},
            "note": ("Each option is a complete valid plan. Points are expected points; the four-week value is the "
                     "optimiser's discounted total against option A. A chip played now is gone, and chip_net says "
                     "what it gains after what keeping it for a better week is worth."),
            "options": table}


class MenuDecider:
    def __init__(self, client: SystemOne):
        self.client = client
        self.records: List[Dict[str, Any]] = []

    def __call__(self, current, projections, rules, gw, chips, *, state, actual, horizon, season, deadline, now,
                 time_limit):
        from scripts.analysis import manager_llm as ml
        recommended, options = planner.plan_options(current, projections, rules, gw, chips, horizon, season=season,
                                                    deadline=deadline, now=now, time_limit=time_limit)
        letters = {chr(ord("A") + i): k for i, k in enumerate(options)}
        values = ml.chip_values(options, {"chips": dict(chips)}) if chips else {}
        st = menu_state(gw, current, dict(chips), options, letters, recommended, values)
        criteria = {letter: (f"{ml.OPTION_TEXT.get(k) or 'the best plan playing ' + ml.CHIP_NAMES[k] + ' now'}"
                             + (" (the optimiser's recommendation)" if k == recommended else ""))
                    for letter, k in letters.items()}
        key, err, ans = recommended, None, {}
        if len(letters) >= 2:
            try:
                ans = self.client.ask(st, {"option": {"type": "choice", "instructions":
                                                      "Which option should the team play this gameweek?",
                                                      "criteria": criteria}})["answers"].get("option") or {}
                key = letters.get(ans.get("choice"), recommended)
            except DecisionModelError as exc:
                err = str(exc)
        entry = options[key].entry
        self.records.append({"gameweek": gw, "recommended": recommended, "chosen": key, "error": err,
                             "probabilities": ans.get("probabilities"), "confidence": ans.get("confidence"),
                             "options": {k: {"chip": o.entry["chip"], "actual": ml.points_of(o.entry, actual),
                                             "projected": o.entry["projected_points"]} for k, o in options.items()}})
        if key != recommended or err:
            log(f"    GW{gw}: rules {recommended}, model {key}" + (f" ERROR {err[:120]}" if err else ""))
        return entry


def cmd_menu(args) -> None:
    data = rp.load_projected(args.proj)
    client = SystemOne(args.model, args.cache)
    decider = MenuDecider(client)
    t0 = time.time()
    res = rp.play_season(data, "default", 1, time_limit=args.time_limit, decide=decider, label=f"menu_{args.model}")
    out = {"season": data["season"], "model": args.model, "llm": res, "decisions": decider.records,
           "calls": client.calls, "seconds": round(client.seconds)}
    if args.default:
        with open(args.default, encoding="utf-8") as f:
            d = json.load(f)
        out["default"] = ({"total": d["total"], "gameweeks": d["path"]} if "path" in d else d)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=str)
    d = out.get("default")
    log(f"Wrote {args.out} in {time.time() - t0:.0f}s: {args.model} menu {res['total']}"
        + (f" vs planner {d['total']} ({res['total'] - d['total']:+d})" if d else "")
        + f"; chips {[(g['gameweek'], g['chip']) for g in res['gameweeks'] if g['chip']]}; {client.calls} calls, "
        f"{client.seconds / max(1, client.calls):.1f}s a call")


def cmd_ping(args) -> None:
    client = SystemOne(args.model, os.devnull if args.no_cache else args.cache)
    t0 = time.perf_counter()
    out = client.ask({"ticket": "I was charged twice. Please refund the extra payment."},
                     {"team": {"type": "choice", "instructions": "Which team should handle this ticket?",
                               "criteria": {"billing": "Payments and refunds", "technical": "Bugs and integrations",
                                            "other": "None of the above"}}})
    print(json.dumps(out, indent=1), f"\n{time.perf_counter() - t0:.1f}s")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, func in (("chips", cmd_chips), ("menu", cmd_menu), ("ping", cmd_ping)):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True, help="tev1 (the 4B) or nimble")
        p.add_argument("--cache", default=".cache/llm_manager/systemone_cache.json")
        p.set_defaults(func=func)
        if name == "chips":
            p.add_argument("logs", nargs="+", help="chip_policy collect logs")
            p.add_argument("--chips", default="freehit,bboost,3xc", help="the chips the model times")
            p.add_argument("--priced", action="store_true", help="also show what keeping each chip is worth, and the net")
            p.add_argument("--out", default="")
        elif name == "menu":
            p.add_argument("--proj", required=True)
            p.add_argument("--default", help="the planner alone on this season (a collect log or play_season JSON)")
            p.add_argument("--time-limit", type=float, default=planner.SOLVE_TIME_LIMIT)
            p.add_argument("--out", required=True)
        else:
            p.add_argument("--no-cache", action="store_true")
    args = ap.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
