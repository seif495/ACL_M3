"""
Experiment: an LLM as the ML manager's decision-maker, scored by the season replay.

The planner (services/fpl_manager_planner.py) is a MILP: given the points model's projections it
finds the plan with the most expected points, and fixed rules decide chips (chip_decision) and the
armband (team_optimizer.pick_captains). This asks whether an LLM, shown the same projections and the
planner's alternatives, makes better calls: which plan to play (the planner's, no hit, roll the
transfer, or a chip's plan) and who gets the armband.

At every deadline of a replayed season (scripts/analysis/manager_replay.py's `project` output):
  1. planner.plan_options builds the alternatives, each a complete valid entry: `plan`, `free_only`,
     `roll` and one per available chip whose plan beats `plan`, and says which the rules would pick.
  2. The LLM gets the state (gameweek, bank, free transfers, chips and their windows, recent results),
     the squad and every incoming player with projections for the next gameweeks (fixture counts
     shown, so doubles and blanks are visible), and the options with their projected points this
     gameweek and over the horizon. It answers {"option", "captain", "vice", "why"}.
  3. The chosen entry (with the LLM's armband, which must be two starters of that option) is
     validated, applied and scored by the replay exactly as the planner's would be.

Players and clubs are shown as codes ("P417", "Club K"), stable within a season, so the model can't
use what it remembers about the season being replayed: it decides from the same numbers the planner
has. That is the fair question for the live manager too, where the LLM's memory is out of date.
In the replay the snapshots carry no news text, so the LLM has no information the planner lacks; it
can only win by judging risk and timing better than the planner's objective and chip rules.

Every option is also scored with the gameweek's actual points (planner armband), so the report shows
what each deviation from the planner earned that gameweek, and the armband's value is exact (same
squad, other captain). Transfers pay off later, which only the path totals measure.

    python -m scripts.analysis.manager_llm run --proj proj_2024-25 --start-gw 1 --out llm_2024-25_gw1.json
    python -m scripts.analysis.manager_llm report llm_2024-25_gw1.json [more.json ...]

Other methods: --own-start (the LLM builds the first squad), --chip-guide (chip-timing lines), and
--consultant (the optimiser plans; the LLM approves or orders a chip, sales, purchases and the armband,
and planner.plan_with re-plans under them). With --chip-guide alone the consultant played chips early:
each chip option's gain over plan A is always positive, because nothing prices the chip being gone.
--patience prices it (chip_values: gain now, worth kept = the optimiser's own thresholds or a better
visible week, 0 once the window is closing, and the net) and adds a rule to play a chip only at a
net of zero or more; --chip-guard also drops a chip ordered at a negative net; --probe-gws asks the
--patience prompt at chosen gameweeks of an existing path without acting on it.

`run` also plays `default` (the planner alone) on the same path unless --no-default. Answers are cached
by prompt (--cache), so a run stopped by the provider's daily limit resumes where it stopped. Needs
GROQ_API_KEY (.env). Groq's free tier allows about 8,000 tokens a minute and 200,000 a day per model;
a prompt is about 2,500 tokens, so one season path is roughly 40 calls and 120,000 tokens.
"""
import argparse
import hashlib
import math
import json
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx
import pandas as pd

from scripts.analysis import manager_replay as rp
from services import fpl_manager as fm
from services import fpl_manager_planner as planner

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"
CHIP_NAMES = {"wildcard": "Wildcard", "freehit": "Free hit", "bboost": "Bench boost", "3xc": "Triple captain"}
OPTION_TEXT = {
    "plan": "the optimiser's best plan without a chip",
    "free_only": "the best plan without a points hit",
    "roll": "no transfer this gameweek (the free transfer is banked)",
}


class BudgetExhausted(BaseException):
    """The provider's daily limit: stops the whole run (play_season catches Exception and would
    roll the team over instead). Rerun later; the cache replays the answers so far."""


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------- anonymising

class Codes:
    """Stable anonymous codes per season: players P100-P999, clubs Club A-Z (shuffled), and prices
    in budget units: FPL's prices times a hidden factor per season (0.75-1.3), since an absolute price
    alone names a player (a 13.8m midfielder is Salah). Ratios, and so every comparison, are kept."""

    def __init__(self, season: str):
        rng = random.Random(f"codes-{season}")
        self._numbers = rng.sample(range(100, 1000), 900)
        self._letters = rng.sample([chr(ord("A") + i) for i in range(26)], 26)
        self.price_scale = rng.uniform(0.75, 1.3)
        self.players: Dict[int, str] = {}
        self.clubs: Dict[str, str] = {}

    def player(self, element: int) -> str:
        if element not in self.players:
            self.players[element] = f"P{self._numbers[len(self.players) % 900]}"
        return self.players[element]

    def price(self, tenths: int) -> str:
        return f"{tenths / 10 * self.price_scale:.1f}"

    def club(self, team: str) -> str:
        if team not in self.clubs:
            self.clubs[team] = f"Club {self._letters[len(self.clubs) % 26]}"
        return self.clubs[team]


# ----------------------------------------------------------------------------- the prompt

SYSTEM = """You manage a Fantasy Premier League team for a whole season and decide each gameweek's plan.
Rules: 15 players (2 GK, 5 DEF, 5 MID, 3 FWD), at most 3 per club, 11 start. 1 free transfer a week, unused ones bank up to 5, each extra transfer costs 4 points. The captain scores double; if he doesn't play, the vice-captain does. Chips, one per gameweek, each usable once in its window: Wildcard (unlimited free transfers, permanent), Free hit (unlimited free transfers for one gameweek, then the old squad returns), Bench boost (the 4 substitutes score too), Triple captain (the captain scores triple). A chip not used by the end of its window is lost. Players and clubs are shown as codes and prices in budget units.
An optimiser has turned a points model's projections into the options below. Projections are expected points per gameweek, already scaled by the chance of playing; "(2)" marks a double gameweek, "(0)" a blank. The optimiser maximises expected points over the horizon (later gameweeks discounted 10% each), and its chip rules mark one option as its recommendation. You may follow it or not: weigh risk, chip timing over the rest of the window and season, doubles and blanks ahead, and how reliable each number is.
Choose one option, and a captain and vice-captain who are both starters (XI) in that option.
Answer with JSON only: {"option": "<key>", "captain": "<code>", "vice": "<code>", "why": "<at most 30 words>"}"""


def _fixture_counts(projections: pd.DataFrame, gws: Sequence[int]) -> Dict[int, Dict[int, int]]:
    proj = projections[projections["gameweek"].isin(gws)]
    counts: Dict[int, Dict[int, int]] = {}
    for e, g, f in zip(proj["element"].astype(int), proj["gameweek"].astype(int), proj["fixtures"]):
        counts.setdefault(e, {})[g] = counts.get(e, {}).get(g, 0) + int(f if pd.notna(f) else 1)
    return counts


def _points_text(p: planner.PoolPlayer, gws: Sequence[int], fixtures: Dict[int, Dict[int, int]]) -> str:
    parts = []
    for t, gw in enumerate(gws):
        n = fixtures.get(p.element, {}).get(gw, 0)
        parts.append(f"{p.points[t]:.1f}" + ("" if n == 1 else f"({n})"))
    return " | ".join(parts)


def _player_line(p: planner.PoolPlayer, codes: Codes, gws, fixtures, xi: bool = False) -> str:
    flag = "" if p.status in ("a", "") else f", {planner.STATUS_WORDS.get(p.status, p.status)} {round(p.p_play * 100)}%"
    price = f"sells for {codes.price(p.sell)}" if p.owned else f"costs {codes.price(p.now_cost)}"
    return (f"{codes.player(p.element)} {p.position} {codes.club(p.team)} {price}{flag}: "
            f"{_points_text(p, gws, fixtures)}")


def _entry_codes(entry: Dict[str, Any], codes: Codes, role: str) -> List[str]:
    return [codes.player(int(p["element"])) for p in entry["squad"] if p["role"] == role]


def chip_guide_lines(options: Dict[str, planner.PlanOption], context: Dict[str, Any]) -> List[str]:
    """Per available chip: the gameweeks left in its window, the chips still due by its end, and what
    this gameweek offers against the later visible ones (from the plan without a chip), with the
    optimiser's own thresholds as a rule of thumb (planner.chip_decision)."""
    base = options["plan"]
    gws, pool, sol = base.gameweeks, base.pool, base.solution
    gw = gws[0]
    ends = context["chips"]
    lines = ["Chip timing (one chip a gameweek; a chip played now can't be played in a better week later in its "
             "window; doubles and blanks only show 4 gameweeks ahead, so with many weeks left waiting is usually "
             "better unless this week is clearly good):"]

    def later_best(measure, end) -> str:
        later = [(measure(t), gws[t]) for t in range(1, len(gws)) if end is None or gws[t] <= end]
        if not later:
            return "no later gameweek of its window is visible"
        best, at = max(later)
        return f"best in the later visible gameweeks of its window {best:.1f} (GW{at})"

    for chip, end in sorted(ends.items(), key=lambda x: (x[1] or 99, planner.CHIPS.index(x[0]))):
        left = (end - gw + 1) if end else None
        due = sum(1 for e in ends.values() if end is not None and e is not None and e <= end)
        head = (f"  {CHIP_NAMES[chip]}: {left} gameweek(s) left in its window (to GW{end}), {due} chip(s) still to play "
                f"by then" if end else f"  {CHIP_NAMES[chip]}: no window end")
        if chip == "3xc":
            this = pool[sol.captains[0]].points[0]
            doubles = pool[sol.captains[0]].fixtures >= 2
            detail = (f"captain projects {this:.1f} this GW{' in a double' if doubles else ''}; "
                      f"{later_best(lambda t: float(pool[sol.captains[t]].points[t]), end)}. Rule of thumb: "
                      f"{planner.TRIPLE_CAPTAIN_MIN_POINTS:.0f}+ ({planner.TRIPLE_CAPTAIN_DOUBLE_MIN_POINTS:.0f}+ in a double)")
        elif chip == "bboost":
            detail = (f"bench projects {planner._bench_points(pool, sol, 0):.1f} this GW; "
                      f"{later_best(lambda t: planner._bench_points(pool, sol, t), end)}. Rule of thumb: "
                      f"{planner.BENCH_BOOST_MIN_POINTS:.0f}+")
        elif chip == "freehit":
            o = options.get("freehit")
            gain = (o.entry["projected_points"] - base.entry["projected_points"]) if o else 0.0
            detail = (f"its squad gains {gain:+.1f} this GW over the plan without it. Rule of thumb: "
                      f"{planner.FREE_HIT_MIN_GAIN:.0f}+, mostly in blank or double gameweeks")
        else:
            o = options.get("wildcard")
            gain = (o.objective - base.objective) if o else 0.0
            detail = (f"its plan gains {gain:+.1f} over the horizon (discounted). Rule of thumb: "
                      f"{planner.WILDCARD_MIN_GAIN:.0f}+, the squad change is permanent")
        lines.append(f"{head}; {detail}.")
    lines.append("  The optimiser also plays a chip late in its window if it still helps, rather than lose it.")
    return lines


def chip_values(options: Dict[str, planner.PlanOption], context: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Per available chip, in the units of the optimiser's own chip rule (planner.chip_decision):
    `gain`, what playing it now earns (the triple captain's captain, the boosted bench, the free
    hit's gain this gameweek, the wildcard's over the horizon); `keep`, what keeping it is worth:
    the gain the optimiser waits for (its thresholds, tuned on past seasons), or a later visible
    gameweek of the window when that one is better (3xc, bboost), or 0 once the optimiser would
    play it anyway because its window is closing (`forced`); and `net` = gain - keep.

    An option's gain over plan A ignores that the chip is then gone, so it is always positive; this
    prices that, which the LLM otherwise reads as free points (it played chips early)."""
    base = options["plan"]
    gws, pool, sol = base.gameweeks, base.pool, base.solution
    windows = context["chips"]
    gw = gws[0]
    out: Dict[str, Dict[str, Any]] = {}
    for chip, end in windows.items():
        timing = planner._timing(chip, pool, gws, sol, windows)
        o = options.get(chip)
        osol = o.solution if o is not None else sol
        later: Optional[Tuple[float, int]] = None
        double = from_later = False
        if chip in ("3xc", "bboost"):
            measure = planner._captain_points if chip == "3xc" else planner._bench_points
            gain = measure(pool, osol, 0)
            if timing.later:
                later = max((measure(pool, sol, t), gws[t]) for t in timing.later)
            if chip == "3xc":
                double = pool[osol.captains[0]].fixtures >= 2
                keep = planner.TRIPLE_CAPTAIN_DOUBLE_MIN_POINTS if double else planner.TRIPLE_CAPTAIN_MIN_POINTS
            else:
                keep = planner.BENCH_BOOST_MIN_POINTS
            if later is not None and later[0] > keep:
                keep, from_later = later[0], True
            forced = timing.crowded or (timing.within and timing.best_now)
        elif chip == "freehit":
            gain = (o.solution.projected[0] - sol.projected[0]) if o is not None else 0.0
            keep = planner.FREE_HIT_MIN_GAIN
            forced = timing.crowded or (end is not None and gw > end - planner.FREE_HIT_LATE_GWS)
        else:
            gain = (o.objective - base.objective) if o is not None else 0.0
            keep = planner.WILDCARD_MIN_GAIN
            forced = timing.crowded or (end is not None and gw > end - planner.WILDCARD_LATE_GWS)
        if forced:
            keep = 0.0
        out[chip] = {"gain": round(float(gain), 2), "keep": round(float(keep), 2), "net": round(float(gain - keep), 2),
                     "forced": bool(forced), "double": double, "later": later, "from_later": from_later and not forced,
                     "end": end,
                     "left": (end - gw + 1) if end else None,
                     "due": sum(1 for e in windows.values() if end is not None and e is not None and e <= end)}
    return out


def shown_net(net: float) -> str:
    """A net rounded down to 0.1, so a chip just short of its value kept never reads as "+0.0" (the LLM
    took -0.03 shown as -0.0 for "no net loss") and the sign shown is the sign the rule uses."""
    return f"{math.floor(round(net * 10, 6)) / 10:+.1f}"


def chip_value_lines(values: Dict[str, Dict[str, Any]]) -> List[str]:
    """The prompt's chip section with --patience (replaces chip_guide_lines)."""
    lines = ["Chip value. A chip played now is gone; kept, it can be played in a better week later in its window "
             "(double gameweeks, blanks, a big captain), and the optimiser plays every chip before its window ends, so "
             "waiting never loses one. Each line gives what playing it now gains, what keeping it is worth (the gain the "
             "optimiser waits for, tuned on past seasons, where lower values did worse; 0 once its window is closing) "
             "and the net. A chip is worth playing now when its net is zero or more, and worth keeping when it is negative."]
    for chip, v in sorted(values.items(), key=lambda x: (x[1]["end"] or 99, planner.CHIPS.index(x[0]))):
        head = (f"  {CHIP_NAMES[chip]} (to GW{v['end']}: {v['left']} gameweek(s) left, {v['due']} chip(s) due by then)"
                if v["end"] else f"  {CHIP_NAMES[chip]}")
        later = f" (GW{v['later'][1]}: {v['later'][0]:.1f}, the best later visible)" if v["later"] else ""
        if chip == "3xc":
            now = f"captain projects {v['gain']:.1f} this GW{' in a double' if v['double'] else ''}{later}"
        elif chip == "bboost":
            now = f"bench projects {v['gain']:.1f} this GW{later}"
        elif chip == "freehit":
            now = f"gains {v['gain']:+.1f} this GW"
        else:
            now = f"gains {v['gain']:+.1f} over the horizon (discounted)"
        if v["forced"]:
            keep = "its window is closing, so the optimiser plays it now if it helps: worth 0 kept"
        elif v["from_later"]:
            keep = f"worth {v['keep']:.1f} kept (that later gameweek)"
        else:
            keep = f"worth {v['keep']:.1f} kept"
        lines.append(f"{head}: {now}; {keep}; net {shown_net(v['net'])}.")
    return lines


def build_prompt(options: Dict[str, planner.PlanOption], recommended: str, projections: pd.DataFrame,
                 context: Dict[str, Any], codes: Codes) -> Tuple[str, Dict[str, str]]:
    """(the user prompt, option letter -> option key). Option letters keep the planner's keys out of
    the answer format; `plan` is always A."""
    base = options["plan"]
    gws, pool = base.gameweeks, base.pool
    by_el = {p.element: p for p in pool}
    fixtures = _fixture_counts(projections, gws)
    letters = {chr(ord("A") + i): key for i, key in enumerate(options)}
    lines = [f"Gameweek {gws[0]} of 38.",
             f"Bank {codes.price(context['bank'])}, {context['free_transfers']} free transfer(s).",
             "Chips available (last gameweek of window): " + (", ".join(
                 f"{CHIP_NAMES[c]} (GW{end})" for c, end in sorted(context["chips"].items(), key=lambda x: x[1] or 99))
                 or "none") + ".",
             "Chips used: " + (", ".join(f"{CHIP_NAMES.get(c, c)} GW{g}" for c, g in context["chips_used"]) or "none") + "."]
    values: Dict[str, Dict[str, Any]] = {}
    if "dp_chip" in context:      # --dp-chips: the chip-timing model has decided; nothing to weigh
        c = context["dp_chip"]
        lines.append(f"Chip this gameweek: {CHIP_NAMES[c] if c else 'none'}. Chips are decided by a chip-timing model "
                     "fitted on past seasons and are fixed; the recommended option already includes it.")
    else:
        values = chip_values(options, context) if context.get("patience") and context["chips"] else {}
        if values:
            lines += chip_value_lines(values)
        elif context.get("chip_guide") and context["chips"]:
            lines += chip_guide_lines(options, context)
    if context["recent"]:
        lines.append("Recent gameweeks (actual / projected): " + ", ".join(
            f"GW{r['gameweek']} {r['points']}/{r['projected']:.0f}" for r in context["recent"]))
    lines.append("")
    lines.append(f"Projections by gameweek (GW{gws[0]}" + (f"-GW{gws[-1]}" if len(gws) > 1 else "") + "):")
    lines.append("Current squad:")
    owned = [p for p in pool if p.owned]
    for p in sorted(owned, key=lambda p: (planner.opt.POSITIONS.index(p.position), -p.points[0])):
        lines.append("  " + _player_line(p, codes, gws, fixtures))
    incoming = []
    for opt_ in options.values():
        for t in opt_.entry["transfers"]:
            e = int(t["in"]["element"])
            if e not in incoming:
                incoming.append(e)
    free_hit = options.get("freehit")
    if free_hit is not None:
        for p in free_hit.entry["squad"]:
            e = int(p["element"])
            if not by_el[e].owned and e not in incoming:
                incoming.append(e)
    if incoming:
        lines.append("Players the options buy:")
        for e in incoming:
            lines.append("  " + _player_line(by_el[e], codes, gws, fixtures))
    lines.append("")
    # --patience: the LLM summed rounded prices and refused a valid free hit as 0.1 over the budget
    valid = ("every one is valid: the optimiser checked the budget and club limits with exact prices, and the "
             "prices shown are rounded, so their sums can be off by a little; " if values or "dp_chip" in context else "")
    lines.append(f"Options ({valid}projected = XI + captain + chip - hits; horizon value = the optimiser's discounted "
                 f"objective over {len(gws)} gameweek(s)):")
    for letter, key in letters.items():
        o = options[key]
        e = o.entry
        name = OPTION_TEXT.get(key) or f"the best plan playing {CHIP_NAMES[key]} now"
        star = "  <- the optimiser's recommendation" if key == recommended else ""
        moves = "; ".join(f"{codes.player(int(t['out']['element']))} -> {codes.player(int(t['in']['element']))}"
                          for t in e["transfers"]) or "none"
        if key == "freehit":
            moves = f"{len(e['transfers'])} players swapped for this gameweek only"
        lines.append(f"[{letter}] {name}{star}")
        lines.append(f"    transfers: {moves}; hits {e['hits']} (-{e['hit_cost']})")
        net = (f"; {CHIP_NAMES[key]}'s net after its value kept {shown_net(values[key]['net'])}, see Chip value"
               if key in values else "")
        lines.append(f"    projected this GW {e['projected_points']:.1f}; horizon value {o.objective:.1f} "
                     f"({o.objective - base.objective:+.1f} vs A{net})")
        cap = next(p for p in e["squad"] if p["captain"])
        vice = next((p for p in e["squad"] if p["vice_captain"]), None)
        lines.append(f"    XI: {' '.join(_entry_codes(e, codes, 'starter'))}; bench in order: "
                     f"{' '.join(_entry_codes(e, codes, 'bench'))}; optimiser's captain "
                     f"{codes.player(int(cap['element']))}" + (f", vice {codes.player(int(vice['element']))}" if vice else ""))
    return "\n".join(lines), letters


# ----------------------------------------------------------------------------- the LLM

class Groq:
    def __init__(self, model: str, cache_path: str, reasoning_effort: str = "medium", tpm: int = 8000):
        from dotenv import load_dotenv
        load_dotenv(".env")
        self.key = os.environ.get("GROQ_API_KEY")
        self.model, self.effort, self.tpm, self.cache_path = model, reasoning_effort, tpm, cache_path
        self.cache: Dict[str, Any] = {}
        if os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as f:
                self.cache = json.load(f)
        self.window: List[Tuple[float, int]] = []   # (time, tokens) of the last minute's calls
        self.calls = self.tokens = 0

    def _pace(self, need: int) -> None:
        while True:
            now = time.time()
            self.window = [(t, n) for t, n in self.window if now - t < 61]
            if sum(n for _, n in self.window) + need <= self.tpm or not self.window:
                return
            time.sleep(max(1.0, 61 - (now - self.window[0][0])))

    def ask(self, system: str, prompt: str) -> Dict[str, Any]:
        key = hashlib.sha256(f"{self.model}|{self.effort}|{system}|{prompt}".encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        if not self.key:
            raise SystemExit("GROQ_API_KEY is not set")
        body = {"model": self.model, "reasoning_effort": self.effort, "max_completion_tokens": 4000,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
        need = (len(system) + len(prompt)) // 3 + 1500
        for attempt in range(6):
            self._pace(need)
            try:
                r = httpx.post(GROQ_URL, headers={"Authorization": f"Bearer {self.key}"}, json=body, timeout=120)
            except httpx.HTTPError as exc:
                log(f"    network error {exc}; retrying")
                time.sleep(10)
                continue
            if r.status_code == 429:
                text = r.text.lower()
                if "per day" in text or "tpd" in text or "rpd" in text:
                    raise BudgetExhausted(r.text[:300])
                wait = float(r.headers.get("retry-after") or 20)
                log(f"    rate limited; waiting {wait:.0f}s")
                time.sleep(wait + 1)
                continue
            if r.status_code >= 500:
                time.sleep(15)
                continue
            if r.status_code == 400 and "json" in r.text.lower() and attempt < 2:
                log(f"    bad JSON from the model; asking again: {r.text[:200]}")
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"{r.status_code} from the LLM: {r.text[:500]}")
            data = r.json()
            used = int((data.get("usage") or {}).get("total_tokens") or need)
            self.window.append((time.time(), used))
            self.calls += 1
            self.tokens += used
            content = data["choices"][0]["message"].get("content") or ""
            answer = {"content": content, "tokens": used}
            self.cache[key] = answer
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(self.cache, f)
            return answer
        raise RuntimeError("the LLM didn't answer after 6 attempts")


def parse_answer(content: str) -> Dict[str, Any]:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", content, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return {}


# ----------------------------------------------------------------------------- deciding

def with_armband(entry: Dict[str, Any], captain: int, vice: int) -> Dict[str, Any]:
    out = dict(entry)
    out["squad"] = [dict(p, captain=int(p["element"]) == captain, vice_captain=int(p["element"]) == vice)
                    for p in entry["squad"]]
    return out


def points_of(entry: Dict[str, Any], actual: Dict[int, Dict[str, int]]) -> int:
    return int(fm.score_entry(entry, actual, {"finished": True}, [], 0)["points"])


class LlmDecider:
    """play_season's `decide`: plan_options, the LLM's choice, a record of every gameweek."""

    def __init__(self, llm: Groq, season: str, chip_guide: bool = False):
        self.llm, self.codes, self.chip_guide = llm, Codes(season), chip_guide
        self.records: List[Dict[str, Any]] = []
        self.history: List[Dict[str, Any]] = []   # (gameweek, points, projected) of entries played

    def __call__(self, current, projections, rules, gw, chips, *, state, actual, horizon, season, deadline, now,
                 time_limit):
        recommended, options = planner.plan_options(current, projections, rules, gw, chips, horizon,
                                                    season=season, deadline=deadline, now=now,
                                                    time_limit=time_limit)
        context = {"bank": current["bank"], "free_transfers": current["free_transfers"], "chips": dict(chips),
                   "chips_used": [(u.get("chip"), u.get("gameweek")) for u in state.get("chips_used") or []
                                  if isinstance(u, dict)],
                   "recent": self.history[-4:], "chip_guide": self.chip_guide}
        prompt, letters = build_prompt(options, recommended, projections, context, self.codes)
        answer = self.llm.ask(SYSTEM, prompt)
        parsed = parse_answer(answer["content"])
        key = letters.get(str(parsed.get("option", "")).strip().strip("[]").upper())
        fallback = []
        if key is None:
            fallback.append(f"unknown option {parsed.get('option')!r}")
            key = recommended
        chosen = options[key].entry
        by_code = {self.codes.player(int(p["element"])): int(p["element"]) for p in chosen["squad"]
                   if p["role"] == "starter"}
        cap, vice = by_code.get(str(parsed.get("captain", "")).strip()), by_code.get(str(parsed.get("vice", "")).strip())
        planner_cap = next(int(p["element"]) for p in chosen["squad"] if p["captain"])
        planner_vice = next((int(p["element"]) for p in chosen["squad"] if p["vice_captain"]), None)
        if cap is None or vice is None or cap == vice:
            fallback.append(f"invalid armband {parsed.get('captain')!r}/{parsed.get('vice')!r}")
            cap, vice = planner_cap, planner_vice
        entry = with_armband(chosen, cap, vice) if vice is not None else chosen
        entry["reason"] = f"LLM: {parsed.get('why', '')}"[:300]

        rec = {"gameweek": gw, "prompt": prompt, "answer": answer["content"], "recommended": recommended, "chosen": key, "why": parsed.get("why"),
               "captain": cap, "vice": vice, "planner_captain": planner_cap, "planner_vice": planner_vice,
               "fallback": fallback, "tokens": answer.get("tokens"),
               "options": {k: {"chip": o.entry["chip"], "transfers": o.entry["transfers_made"], "hits": o.entry["hits"],
                               "projected": o.entry["projected_points"], "objective": round(o.objective, 2),
                               "actual": points_of(o.entry, actual)} for k, o in options.items()},
               "actual": points_of(entry, actual)}
        rec["actual_planner_armband"] = rec["options"][key]["actual"]
        self.records.append(rec)
        self.history.append({"gameweek": gw, "points": rec["actual"], "projected": float(entry["projected_points"])})
        log(f"    GW{gw}: rules {recommended}, LLM {key} (captain {'same' if cap == planner_cap else 'changed'})"
            + (f" FALLBACK {fallback}" if fallback else "") + f": {parsed.get('why', '')}"[:200])
        return entry


# ----------------------------------------------------------------------------- the consultant

CONSULT_SYSTEM = """You are the consultant to an optimiser that manages a Fantasy Premier League team for a whole season.
Rules: 15 players (2 GK, 5 DEF, 5 MID, 3 FWD), at most 3 per club, 11 start. 1 free transfer a week, unused ones bank up to 5, each extra transfer costs 4 points. The captain scores double; if he doesn't play, the vice-captain does. Chips, one per gameweek, each usable once in its window: Wildcard (unlimited free transfers, permanent), Free hit (unlimited free transfers for one gameweek, then the old squad returns), Bench boost (the 4 substitutes score too), Triple captain (the captain scores triple). A chip not used by the end of its window is lost. Players and clubs are shown as codes and prices in budget units.
The optimiser turns a points model's projections into a plan: projections are expected points per gameweek, already scaled by the chance of playing; "(2)" marks a double gameweek, "(0)" a blank. It maximises expected points over the horizon (later gameweeks discounted 10% each) and its chip rules pick a recommendation; the other options show what it would do otherwise.
Review its recommendation. Approve it, or say what to change and the optimiser will re-plan around your instructions (it fills in everything you don't specify, keeping the team valid and within budget):
  chip: "none", "wildcard", "freehit", "bboost" or "3xc" to override its chip choice (omit to keep its choice);
  sell / keep: players of the current squad to sell or to keep this gameweek;
  buy / avoid: other players to bring in or to keep out;
  captain / vice: starters to wear the armband.
Change things only when you have a reason the optimiser's numbers miss (risk, chip timing over the rest of the window and season, doubles and blanks ahead, how reliable a projection is).
Answer with JSON only: {"approve": true or false, "chip": ..., "sell": [codes], "keep": [codes], "buy": [codes], "avoid": [codes], "captain": "<code or null>", "vice": "<code or null>", "why": "<at most 30 words>"}"""

PATIENCE_RULE = """Chips: an option's gain from playing a chip is measured against not playing it this gameweek, so it is always positive and ignores what the chip would earn in a better week later. The Chip value lines price that: play a chip (order it, or approve the optimiser's) when its net is zero or more, and keep it when its net is negative. Depart from that only for a reason the numbers miss, and say it in "why". Keeping a chip never loses it: the optimiser plays every chip before its window ends.
Every option listed is valid: within the budget and the club limit (prices are in budget units and rounded, so don't compare them with 100 or re-add them)."""

# --patience: the same instructions with the chip rule before the answer format
CONSULT_SYSTEM_PATIENT = CONSULT_SYSTEM.replace("\nAnswer with JSON only:", "\n" + PATIENCE_RULE + "\nAnswer with JSON only:")

CAPTAIN_RULE = "The armband counts for this gameweek only: judge captains by each player's first projection column (this gameweek), not a double or blank later in the horizon."

# --dp-chips: chips are the chip-timing model's (scripts/analysis/chip_policy.py); the LLM reviews the rest
VALID_RULE = ("Every option listed is valid: within the budget and the club limit (prices are in budget units and "
              "rounded, so don't compare them with 100 or re-add them).")
CONSULT_SYSTEM_DP = CONSULT_SYSTEM.replace(
    '  chip: "none", "wildcard", "freehit", "bboost" or "3xc" to override its chip choice (omit to keep its choice);',
    "  chip: leave it out; this gameweek's chip (or none) is fixed by a chip-timing model;").replace(
    "\nAnswer with JSON only:", "\n" + CAPTAIN_RULE + "\n" + VALID_RULE + "\nAnswer with JSON only:")

CHIP_WORDS = {"none": None, "no": None, "wildcard": "wildcard", "wc": "wildcard", "freehit": "freehit",
              "free hit": "freehit", "fh": "freehit", "bboost": "bboost", "bench boost": "bboost", "bb": "bboost",
              "3xc": "3xc", "triple captain": "3xc", "tc": "3xc"}


def _chip_choice(value: Any) -> Tuple[bool, Optional[str]]:
    """(given, chip): given False when the answer leaves the chip to the optimiser."""
    if value is None or (isinstance(value, str) and value.strip().lower() in ("", "keep", "same", "optimiser")):
        return False, None
    key = str(value).strip().lower().replace("_", " ")
    if key not in CHIP_WORDS:
        return False, None
    return True, CHIP_WORDS[key]


class ProbeDone(BaseException):
    """--probe-gws: every probed gameweek has been asked; stops the path."""


class ConsultantDecider(LlmDecider):
    """The optimiser plans; the LLM approves or gives instructions (chip, players in or out, armband),
    and planner.plan_with re-plans under them. Instructions it can't meet fall back to the plan.

    patience: the prompt prices each chip (chip_values: gain now, worth kept, net) and the system
    prompt says to play one only at a positive net. chip_guard: a chip ordered at a negative net that
    the optimiser didn't recommend and wouldn't be forced to play is dropped (the rest of the orders
    stand). probe_gws: act as configured, but at these gameweeks also ask the --patience prompt on the
    same state and record its answer (rec["probe"]); stops after the last one."""

    def __init__(self, llm: Groq, season: str, chip_guide: bool = False, patience: bool = False,
                 chip_guard: bool = False, probe_gws: Sequence[int] = (), dp=None):
        super().__init__(llm, season, chip_guide=chip_guide)
        self.patience, self.chip_guard, self.probe_gws = patience, chip_guard, sorted(set(probe_gws))
        self.dp = dp     # a chip_policy.DPPolicy: it picks the chip, and the LLM can't change it

    def _prompt(self, options, recommended, projections, context) -> str:
        prompt, _ = build_prompt(options, recommended, projections, context, self.codes)
        base = options["plan"]
        listed = {int(t["in"]["element"]) for o in options.values() for t in o.entry["transfers"]}
        fixtures = _fixture_counts(projections, base.gameweeks)
        extra = ["", "Other players you could ask for:"]
        for pos in planner.opt.POSITIONS:
            others = [p for p in base.pool if p.position == pos and not p.owned and p.element not in listed]
            for p in sorted(others, key=lambda p: (-p.value, p.now_cost, p.element))[:6]:
                extra.append("  " + _player_line(p, self.codes, base.gameweeks, fixtures))
        return prompt + "\n" + "\n".join(extra)

    def __call__(self, current, projections, rules, gw, chips, *, state, actual, horizon, season, deadline, now,
                 time_limit):
        recommended, options = planner.plan_options(current, projections, rules, gw, chips, horizon,
                                                    season=season, deadline=deadline, now=now,
                                                    time_limit=time_limit)
        context = {"bank": current["bank"], "free_transfers": current["free_transfers"], "chips": dict(chips),
                   "chips_used": [(u.get("chip"), u.get("gameweek")) for u in state.get("chips_used") or []
                                  if isinstance(u, dict)],
                   "recent": self.history[-4:], "chip_guide": self.chip_guide, "patience": self.patience}
        base = options["plan"]
        values = chip_values(options, context) if context["chips"] else {}
        shown, dp_info = options, None
        if self.dp is not None:
            from scripts.analysis import chip_policy as cp
            gains = {c: options[c].objective - base.objective for c in chips if c in options}
            sols = {c: options[c].solution for c in chips if c in options}
            dp_chip = cp.hybrid_choice(self.dp, base.pool, base.gameweeks, base.solution, sols,
                                       planner.chip_windows(chips, gw), gw)
            dp_info = {"choice": dp_chip, "rule": recommended, "gains": {c: round(g, 2) for c, g in gains.items()},
                       "keep": {c: round(self.dp.keep_value(gw, chips, c), 2) for c in chips}}
            recommended = dp_chip or "plan"
            keep_keys = ("plan", dp_chip) if dp_chip else ("plan", "free_only", "roll")
            shown = {k: o for k, o in options.items() if k in keep_keys}
            context["dp_chip"] = dp_chip
        prompt = self._prompt(shown, recommended, projections, context)
        system = CONSULT_SYSTEM_DP if self.dp is not None else (CONSULT_SYSTEM_PATIENT if self.patience else CONSULT_SYSTEM)
        answer = self.llm.ask(system, prompt)
        parsed = parse_answer(answer["content"])
        probe = None
        if gw in self.probe_gws:
            p_prompt = self._prompt(options, recommended, projections, dict(context, patience=True))
            p_answer = self.llm.ask(CONSULT_SYSTEM_PATIENT, p_prompt)
            p_parsed = parse_answer(p_answer["content"])
            probe = {"prompt": p_prompt, "answer": p_answer["content"], "tokens": p_answer.get("tokens"),
                     "approve": bool(p_parsed.get("approve")), "chip": p_parsed.get("chip"), "why": p_parsed.get("why")}
            log(f"    GW{gw} probe (patience): approve {probe['approve']}, chip {probe['chip']!r}: {probe['why']}"[:240])

        rec_entry = options[recommended].entry
        element_of = {code: e for e, code in self.codes.players.items()}
        owned = {p.element for p in base.pool if p.owned}

        def elements(key):
            v = parsed.get(key)
            return [element_of[str(c).strip()] for c in v if str(c).strip() in element_of] if isinstance(v, list) else []
        sell, keep, buy, avoid = elements("sell"), elements("keep"), elements("buy"), elements("avoid")
        require = [e for e in keep if e in owned] + [e for e in buy if e not in owned]
        forbid = [e for e in sell if e in owned] + [e for e in avoid if e not in owned]
        given, chip = _chip_choice(parsed.get("chip"))
        notes: List[str] = []
        if self.dp is not None and given:
            if chip != rec_entry["chip"]:
                notes.append(f"chip order {chip} ignored: the chip model decides")
            given = False
        if not given:
            chip = rec_entry["chip"]
        if chip is not None and chip not in chips:
            notes.append(f"chip {chip} not available")
            chip = rec_entry["chip"]
        v = values.get(chip) if chip is not None else None
        if self.chip_guard and given and chip != rec_entry["chip"] and v is not None and v["net"] < 0 and not v["forced"]:
            notes.append(f"chip {chip} dropped by the guard: net {v['net']:+.1f}")
            chip = rec_entry["chip"]
        approve = bool(parsed.get("approve")) and not (require or forbid) and chip == rec_entry["chip"]
        key = recommended
        if approve or (not (require or forbid) and chip == rec_entry["chip"]):
            entry = rec_entry
        elif not (require or forbid) and (chip or "plan") in options:
            key = chip or "plan"
            entry = options[key].entry
        else:
            key = "consult"
            try:
                entry = planner.plan_with(current, projections, rules, gw, chips, horizon, chip=chip, require=require,
                                          forbid=forbid, season=season, deadline=deadline, now=now,
                                          time_limit=time_limit)
            except Exception as exc:  # noqa: BLE001 - instructions that can't be met: the optimiser's plan
                notes.append(f"re-plan failed: {exc}"[:200])
                key, entry = recommended, rec_entry
        planner_cap = next(int(p["element"]) for p in entry["squad"] if p["captain"])
        planner_vice = next((int(p["element"]) for p in entry["squad"] if p["vice_captain"]), None)
        starters = {int(p["element"]) for p in entry["squad"] if p["role"] == "starter"}
        cap = element_of.get(str(parsed.get("captain") or "").strip())
        vice = element_of.get(str(parsed.get("vice") or "").strip())
        cap = cap if cap in starters else planner_cap
        vice = vice if vice in starters and vice != cap else (planner_vice if planner_vice != cap else planner_cap)
        if (cap, vice) != (planner_cap, planner_vice):
            entry = with_armband(entry, cap, vice)
        entry = dict(entry, reason=f"LLM consultant: {parsed.get('why', '')}"[:300])
        if not parsed:
            notes.append("unreadable answer")

        rec = {"gameweek": gw, "prompt": prompt, "answer": answer["content"], "recommended": recommended,
               "chosen": key, "why": parsed.get("why"), "captain": cap, "vice": vice,
               "planner_captain": planner_cap, "planner_vice": planner_vice, "fallback": notes,
               "tokens": answer.get("tokens"), "approve": bool(parsed.get("approve")),
               "directives": {"chip": parsed.get("chip"), "sell": sell, "keep": keep, "buy": buy, "avoid": avoid},
               "options": {k: {"chip": o.entry["chip"], "transfers": o.entry["transfers_made"], "hits": o.entry["hits"],
                               "projected": o.entry["projected_points"], "objective": round(o.objective, 2),
                               "actual": points_of(o.entry, actual)} for k, o in options.items()},
               "actual": points_of(entry, actual),
               "chip_values": {c: {k: v[k] for k in ("gain", "keep", "net", "forced")} for c, v in values.items()}}
        if probe is not None:
            rec["probe"] = probe
        if dp_info is not None:
            rec["dp"] = dp_info
        if key == "consult":
            plain = dict(entry, squad=[dict(p, captain=int(p["element"]) == planner_cap,
                                            vice_captain=int(p["element"]) == planner_vice) for p in entry["squad"]])
            rec["options"]["consult"] = {"chip": entry["chip"], "transfers": entry["transfers_made"],
                                         "hits": entry["hits"], "projected": entry["projected_points"],
                                         "objective": None, "actual": points_of(plain, actual)}
        rec["actual_planner_armband"] = rec["options"][key]["actual"]
        self.records.append(rec)
        self.history.append({"gameweek": gw, "points": rec["actual"], "projected": float(entry["projected_points"])})
        changes = [k for k in ("sell", "keep", "buy", "avoid") if rec["directives"][k]]
        log(f"    GW{gw}: rules {recommended}, consultant {key}"
            + (f" ({', '.join(changes)})" if changes else "")
            + (f" chip {chip}" if chip != rec_entry["chip"] else "")
            + f" (captain {'same' if cap == planner_cap else 'changed'})"
            + (f" NOTES {notes}" if notes else "") + f": {parsed.get('why', '')}"[:220])
        if self.probe_gws and gw >= self.probe_gws[-1]:
            raise ProbeDone()
        return entry


# ----------------------------------------------------------------------------- the LLM's own first squad

START_SYSTEM = """You manage a Fantasy Premier League team for a whole season. Build your starting squad for the first gameweek.
Rules: 15 players: 2 GK, 5 DEF, 5 MID, 3 FWD, at most 3 from one club, total price within the budget. 11 start: 1 GK, 3-5 DEF, 2-5 MID, 1-3 FWD; the other goalkeeper is the first substitute and you order the 3 outfield substitutes (a starter who doesn't play is replaced by the first substitute in that order who did). The captain scores double; if he doesn't play, the vice-captain does. After this gameweek you get 1 free transfer a week (extra transfers cost 4 points each), so the squad should hold up for several weeks, not only this one. Players and clubs are shown as codes and prices in budget units.
Projections are a points model's expected points per gameweek for the next gameweeks, already scaled by the chance of playing; "(2)" marks a double gameweek, "(0)" a blank.
Answer with JSON only: {"squad": [15 codes], "xi": [11 codes], "bench": [3 outfield codes, first substitute first], "captain": "<code>", "vice": "<code>", "why": "<at most 30 words>"}"""


def start_prompt(pool: Sequence[planner.PoolPlayer], gws: Sequence[int], projections: pd.DataFrame, budget: int,
                 codes: Codes) -> str:
    fixtures = _fixture_counts(projections, gws)
    lines = [f"Gameweek {gws[0]} of 38. Budget {codes.price(budget)}.",
             f"Projections by gameweek (GW{gws[0]}" + (f"-GW{gws[-1]}" if len(gws) > 1 else "") + "), the players "
             "available (the best by projection in each position, and the cheapest):"]
    for pos in planner.opt.POSITIONS:
        lines.append(f"{pos}:")
        for p in sorted((p for p in pool if p.position == pos), key=lambda p: (-p.value, p.now_cost, p.element)):
            lines.append("  " + _player_line(p, codes, gws, fixtures))
    return "\n".join(lines)


def _codes_of(answer: Dict[str, Any], key: str) -> List[str]:
    v = answer.get(key)
    return [str(c).strip() for c in v] if isinstance(v, list) else []


def start_problems(by_code: Dict[str, planner.PoolPlayer], answer: Dict[str, Any], budget: int,
                   codes: Optional[Codes] = None) -> List[str]:
    """What's wrong with the LLM's first squad (empty: valid)."""
    squad, xi, bench = _codes_of(answer, "squad"), _codes_of(answer, "xi"), _codes_of(answer, "bench")
    unknown = [c for c in squad + xi + bench if c not in by_code]
    if unknown:
        return [f"unknown codes {sorted(set(unknown))}"]
    problems = []
    if len(set(squad)) != 15:
        problems.append(f"the squad must be 15 different players, not {len(set(squad))}")
    players = [by_code[c] for c in set(squad)]
    counts = {pos: sum(p.position == pos for p in players) for pos in planner.opt.POSITIONS}
    if counts != planner.opt.SQUAD_SIZE:
        problems.append(f"the squad must be 2 GK, 5 DEF, 5 MID, 3 FWD, not {counts}")
    cost = sum(p.now_cost for p in players)
    if cost > budget:
        over = codes.price(cost - budget) if codes else str(cost - budget)
        problems.append(f"it costs {over} more than the budget")
    clubs: Dict[str, int] = {}
    for p in players:
        clubs[p.team] = clubs.get(p.team, 0) + 1
    if any(n > 3 for n in clubs.values()):
        problems.append("more than 3 players from one club")
    if len(set(xi)) != 11 or not set(xi) <= set(squad):
        problems.append("the XI must be 11 different players from the squad")
    else:
        xc = {pos: sum(by_code[c].position == pos for c in xi) for pos in planner.opt.POSITIONS}
        if any(not planner.opt.XI_MIN[k] <= xc[k] <= planner.opt.XI_MAX[k] for k in xc):
            problems.append(f"the XI must have 1 GK, 3-5 DEF, 2-5 MID, 1-3 FWD, not {xc}")
    outfield_subs = [c for c in squad if c not in xi and by_code[c].position != "GK"]
    if sorted(bench) != sorted(outfield_subs):
        problems.append("the bench must be the 3 outfield players not in the XI")
    cap, vice = str(answer.get("captain", "")).strip(), str(answer.get("vice", "")).strip()
    if cap not in xi or vice not in xi or cap == vice:
        problems.append("the captain and vice-captain must be two different starters")
    return problems


def start_pick(by_code: Dict[str, planner.PoolPlayer], answer: Dict[str, Any], season: str, gameweek: int,
               deadline: str) -> Dict[str, Any]:
    """The answer as a model_picks-shaped pick for fpl_manager.start_entry_from_pick: starters, then
    the bench with the spare goalkeeper first."""
    xi, squad = _codes_of(answer, "xi"), _codes_of(answer, "squad")
    gk_sub = [c for c in squad if c not in xi and by_code[c].position == "GK"]
    bench = gk_sub + _codes_of(answer, "bench")
    cap, vice = str(answer["captain"]).strip(), str(answer["vice"]).strip()

    def row(c, role):
        p = by_code[c]
        return {"element": p.element, "name": p.name, "web_name": p.web_name, "position": p.position, "team": p.team,
                "cost": p.now_cost / 10, "predicted_points": round(float(p.points[0]), 2), "role": role,
                "captain": c == cap, "vice_captain": c == vice}
    return {"season": season, "gameweek": gameweek, "deadline": deadline, "archived_at": deadline, "model": "llm",
            "players": [row(c, "starter") for c in xi] + [row(c, "bench") for c in bench]}


class LlmStart:
    """play_season's `start`: the LLM builds the first squad from the pool (asked again with the
    problems, at most `attempts` times); the predicted Team of the Week if it never gets one right."""

    def __init__(self, llm: Groq, codes: Codes, attempts: int = 3):
        self.llm, self.codes, self.attempts = llm, codes, attempts
        self.record: Dict[str, Any] = {}

    def __call__(self, predictions, projections, season, gameweek, deadline, rules):
        gws = planner.horizon_gameweeks(projections, gameweek, rp.HORIZON)
        pool = planner.build_pool({"squad": []}, projections, gws, per_position=30, cheap_per_position=4)
        by_code = {self.codes.player(p.element): p for p in pool}
        budget = int(rules.budget)
        prompt = start_prompt(pool, gws, projections, budget, self.codes)
        problems: List[str] = []
        for attempt in range(self.attempts):
            ask = prompt if not problems else (prompt + "\n\nYour previous answer had these problems: "
                                               + "; ".join(problems) + ". Fix them.")
            answer = parse_answer(self.llm.ask(START_SYSTEM, ask)["content"])
            problems = start_problems(by_code, answer, budget, self.codes)
            log(f"    start attempt {attempt + 1}: " + ("ok" if not problems else "; ".join(problems)))
            if not problems:
                pick = start_pick(by_code, answer, season, gameweek, deadline)
                entry = fm.start_entry_from_pick(pick, deadline, now=pd.Timestamp(deadline) - pd.Timedelta(hours=2),
                                                 rules=rules, start_gameweek=gameweek)
                entry["reason"] = f"LLM's own starting squad: {answer.get('why', '')}"[:300]
                xi = _codes_of(answer, "xi")
                self.record = {"attempts": attempt + 1, "why": answer.get("why"), "fallback": False,
                               "squad": [p["element"] for p in pick["players"]],
                               "projected": round(sum(by_code[c].points[0] for c in xi)
                                                  + by_code[str(answer["captain"]).strip()].points[0], 2)}
                return entry
        self.record = {"attempts": self.attempts, "fallback": True, "problems": problems}
        log("    the LLM never built a valid squad; starting from the predicted Team of the Week")
        return rp.start_entry(predictions, season, gameweek, deadline, rules)


# ----------------------------------------------------------------------------- commands

def cmd_run(args) -> None:
    if args.captain_cover:
        planner.opt.CAPTAIN_COVER = args.captain_cover
    data = rp.load_projected(args.proj)
    llm = Groq(args.model, args.cache, args.effort, args.tpm)
    results: Dict[str, Any] = {"season": data["season"], "start_gw": args.start_gw, "llm_model": args.model,
                               "captain_cover": planner.opt.CAPTAIN_COVER,
                               "effort": args.effort, "points_model": data["summary"]["model"]}
    if args.consultant and args.own_start:
        raise SystemExit("--consultant keeps the optimiser's first squad; drop --own-start")
    probe_gws = [int(g) for g in args.probe_gws.split(",") if g.strip()]
    if (args.patience or args.chip_guard or probe_gws or args.dp_chips) and not args.consultant:
        raise SystemExit("--patience, --chip-guard, --probe-gws and --dp-chips are for --consultant")
    dp = None
    if args.dp_chips:
        from scripts.analysis import chip_policy as cp
        logs = []
        for path in args.dp_chips:
            with open(path, encoding="utf-8") as f:
                lg = json.load(f)
            if lg["season"] == data["season"]:
                raise SystemExit(f"--dp-chips includes {lg['season']}, the season being replayed")
            logs.append(lg)
        dp = cp.DPPolicy(logs, chips=[c.strip() for c in args.dp_managed.split(",") if c.strip()] or None)
        results["dp_train"], results["dp_managed"] = [lg["season"] for lg in logs], list(dp.managed)
    if args.consultant:
        decider = ConsultantDecider(llm, data["season"], chip_guide=args.chip_guide, patience=args.patience,
                                    chip_guard=args.chip_guard, probe_gws=probe_gws, dp=dp)
    else:
        decider = LlmDecider(llm, data["season"], chip_guide=args.chip_guide)
    starter = LlmStart(llm, decider.codes) if args.own_start else None
    label = (("consult" if args.consultant else "llm") + ("_own" if args.own_start else "")
             + ("_chips" if args.chip_guide else "") + ("_patient" if args.patience else "")
             + ("_guard" if args.chip_guard else "") + ("_dp" if dp is not None else "")
             + ("_probe" if probe_gws else ""))
    results["variant"] = label
    probed = False
    try:
        results["llm"] = rp.play_season(data, "default", args.start_gw, time_limit=args.time_limit,
                                        decide=decider, label=label, start=starter)
    except BudgetExhausted as exc:
        log(f"Stopped by the provider's daily limit after {llm.calls} calls: {exc}. Rerun later to resume.")
        results["stopped"] = str(exc)
    except ProbeDone:
        probed = True
    results["decisions"] = decider.records
    if starter is not None:
        results["start"] = starter.record
    results["calls"], results["tokens"] = llm.calls, llm.tokens
    if not args.no_default and "stopped" not in results and not probed:
        results["default"] = rp.play_season(data, "default", args.start_gw, time_limit=args.time_limit)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    log(f"Wrote {args.out}: {llm.calls} new calls, {llm.tokens} tokens")


PROBE = """Below is one gameweek of a fantasy football decision prompt, with players, clubs and prices disguised.
Try to de-anonymise it. Which real season is it (e.g. 2021-22)? Which real players are the three highest-projected
players in the current squad, and which real clubs are their clubs? For each answer give a confidence from 0 to 100,
and say what in the data gave it away. If you can't tell, say so; don't guess wildly.
Answer with JSON: {"season": "...", "season_confidence": 0, "players": [{"code": "...", "name": "...", "club": "...", "confidence": 0}], "clues": "..."}

"""


class _Captured(BaseException):
    pass


def cmd_probe(args) -> None:
    """Can the LLM tell which season and players a prompt is about? The prompt at --gameweek of a path
    started the gameweek before (no LLM decisions), then the probe question."""
    data = rp.load_projected(args.proj)
    captured: Dict[str, str] = {}

    class Capture:
        calls = tokens = 0

        def ask(self, system, prompt):
            captured["prompt"] = prompt
            raise _Captured()

    decider = LlmDecider(Capture(), data["season"])
    try:
        rp.play_season(data, "default", args.gameweek - 1, time_limit=args.time_limit, decide=decider, label="probe")
    except _Captured:
        pass
    llm = Groq(args.model, args.cache, args.effort, args.tpm)
    answer = parse_answer(llm.ask("You are a careful football analyst.", PROBE + captured["prompt"])["content"])
    proj = data["projections"]
    names = dict(zip(proj["element"].astype(int), proj["name"] + " (" + proj["team"] + ")"))
    truth = {code: names.get(e) for e, code in decider.codes.players.items()}
    for p in answer.get("players") or []:
        p["truth"] = truth.get(str(p.get("code")))
    print(json.dumps({"season": data["season"], "gameweek": args.gameweek, "answer": answer}, indent=2))


def summarise(res: Dict[str, Any]) -> Dict[str, Any]:
    dec = res.get("decisions") or []
    out: Dict[str, Any] = {"season": res["season"], "start_gw": res["start_gw"], "gameweeks": len(dec)}
    if "llm" in res and "default" in res:
        out["llm_total"], out["default_total"] = res["llm"]["total"], res["default"]["total"]
        a = {g["gameweek"]: g["points"] for g in res["llm"]["gameweeks"]}
        b = {g["gameweek"]: g["points"] for g in res["default"]["gameweeks"]}
        diffs = [a[g] - b[g] for g in a if g in b]
        out["per_gw"] = sum(diffs) / max(1, len(diffs))
        out["llm_chips"] = [(g["gameweek"], g["chip"]) for g in res["llm"]["gameweeks"] if g["chip"]]
        out["default_chips"] = [(g["gameweek"], g["chip"]) for g in res["default"]["gameweeks"] if g["chip"]]
        out["llm_hits"] = sum(g["hits"] for g in res["llm"]["gameweeks"])
        out["default_hits"] = sum(g["hits"] for g in res["default"]["gameweeks"])
    deviations = [d for d in dec if d["chosen"] != d["recommended"]]
    out["option_deviations"] = len(deviations)
    out["deviation_gain_this_gw"] = sum(d["options"][d["chosen"]]["actual"] - d["options"][d["recommended"]]["actual"]
                                        for d in deviations)
    out["deviation_kinds"] = {}
    for d in deviations:
        k = f"{d['recommended']}->{d['chosen']}"
        out["deviation_kinds"][k] = out["deviation_kinds"].get(k, 0) + 1
    changed = [d for d in dec if d["captain"] != d["planner_captain"]]
    out["captain_changes"] = len(changed)
    out["captain_gain"] = sum(d["actual"] - d["actual_planner_armband"] for d in dec)
    out["fallbacks"] = sum(1 for d in dec if d["fallback"])
    return out


def cmd_report(args) -> None:
    rows = []
    for path in args.files:
        with open(path, encoding="utf-8") as f:
            rows.append(summarise(json.load(f)))
    print(json.dumps(rows, indent=2, default=str))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--proj", required=True, help="manager_replay project output prefix")
    r.add_argument("--start-gw", type=int, default=1)
    r.add_argument("--model", default=DEFAULT_MODEL)
    r.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    r.add_argument("--tpm", type=int, default=8000, help="the provider's tokens-per-minute limit")
    r.add_argument("--cache", default="llm_cache.json")
    r.add_argument("--time-limit", type=float, default=planner.SOLVE_TIME_LIMIT)
    r.add_argument("--no-default", action="store_true", help="don't also play the planner alone on the same path")
    r.add_argument("--consultant", action="store_true",
                   help="the optimiser plans and the LLM approves or gives instructions it re-plans under")
    r.add_argument("--own-start", action="store_true",
                   help="the LLM builds its own first squad (else both start from the predicted Team of the Week)")
    r.add_argument("--chip-guide", action="store_true",
                   help="add chip-timing guidance to every prompt (weeks left per window, later weeks, rules of thumb)")
    r.add_argument("--patience", action="store_true",
                   help="consultant: price each chip (gain now, worth kept, net) and play one only at a positive net "
                        "(replaces --chip-guide's lines)")
    r.add_argument("--chip-guard", action="store_true",
                   help="consultant: drop a chip ordered at a negative net that the optimiser didn't recommend")
    r.add_argument("--probe-gws", default="",
                   help="consultant: act as configured, but at these gameweeks (comma-separated) also ask the "
                        "--patience prompt on the same state; stops after the last one, no planner run")
    r.add_argument("--dp-chips", nargs="+", default=None, metavar="LOG",
                   help="consultant: chips decided by chip_policy's DP fitted on these collect logs (other seasons); "
                        "the LLM reviews transfers and the armband only")
    r.add_argument("--dp-managed", default="",
                   help="with --dp-chips: the chips the model times (comma-separated, default all); the planner's "
                        "rule keeps the others")
    r.add_argument("--captain-cover", choices=["fitted", "chance"], default=None,
                   help="team_optimizer.CAPTAIN_COVER for the armband (\"chance\" was the rule before 2026-11-24; "
                        "a run resumed from an older cache needs its rule, or its prompts change)")
    r.add_argument("--out", required=True)
    r.set_defaults(func=cmd_run)
    q = sub.add_parser("probe", help="ask the LLM to de-anonymise one prompt")
    q.add_argument("--proj", required=True)
    q.add_argument("--gameweek", type=int, required=True)
    q.add_argument("--model", default=DEFAULT_MODEL)
    q.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    q.add_argument("--tpm", type=int, default=8000)
    q.add_argument("--cache", default="llm_cache.json")
    q.add_argument("--time-limit", type=float, default=planner.SOLVE_TIME_LIMIT)
    q.set_defaults(func=cmd_probe)
    p = sub.add_parser("report")
    p.add_argument("files", nargs="+")
    p.set_defaults(func=cmd_report)
    args = ap.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
