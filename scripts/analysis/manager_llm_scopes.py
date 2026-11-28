"""
Experiment: an LLM as the ML manager's decision-maker, one decision at a time or all of them,
scored by the season replay.

The planner (services/fpl_manager_planner.py) is a MILP: from the points model's projections it
finds the plan with the most expected points; fixed rules decide chips (chip_decision), and the
XI, bench order and armband come from team_optimizer. This asks whether an LLM, shown the same
projections, makes better calls, and on which decisions. Each decision is a scope the LLM can take
over while the optimiser keeps the rest:

  armband    captain and vice-captain
  lineup     the XI and the substitutes' order (the armband then by the optimiser, unless armband too)
  chips      whether and which chip to play (the optimiser builds the chip's plan)
  transfers  which players to sell and buy, hits included (any shown players, not the optimiser's moves)
  squad      the whole 15 when a wildcard or free hit is played (else the optimiser builds it)
  plans      pick one of the optimiser's alternatives (its plan, no hit, roll the transfer, each
             chip's plan): a cheaper middle ground for chips and transfers together

VARIANTS name the combinations tried (llm_all: everything except the first squad, which every path
starts from the predicted Team of the Week, as the live manager did).

What gets measured, and how:
  * The XI, bench order and armband carry nothing over to later gameweeks, so `inplace` plays the
    planner's own path and asks the LLM at every gameweek: once for the armband of the planner's
    XI, once for the XI, bench order and armband. Both are scored with that gameweek's actual points
    against the planner's choice on the same squad: an exact paired comparison, no path noise.
    "lineup" in its report is the LLM's XI and bench with the optimiser's armband for that XI.
  * Chips, transfers and squads change everything after them, so `run` plays a whole path with
    the LLM deciding its scopes, and also the planner alone on the same path (--no-default to skip),
    as scripts/analysis/manager_replay.py's variants are compared. One path is noisy: a start
    gameweek moved a variant's lead by up to 180 points (2026-10-30), so pool several paths.
    Each gameweek also records what the planner's own entry would have scored from the same state.

Every LLM-built entry is checked by fpl_manager.validate_entry. An invalid answer gets one repair
request with the errors; if that fails too the optimiser's entry is played and the gameweek counts
as a fallback.

Players and clubs are codes ("P417", "Club K"), stable within a season, so the LLM can't use what
it remembers about the season being replayed: it decides from the numbers the optimiser has. In the
replay the snapshots carry no news text, so the LLM has no information the optimiser lacks; it can
only win by judging risk, timing and the model's errors better than the optimiser's objective.
--no-hints hides the optimiser's suggestions (its moves, chip gains and lineup) from the prompts.

    python -m scripts.analysis.manager_llm_scopes inplace --proj proj_2024-25 --start-gw 1 --out inplace_2024-25_gw1.json
    python -m scripts.analysis.manager_llm_scopes run --proj proj_2024-25 --variant llm_chips --start-gw 1 --out chips_2024-25_gw1.json
    python -m scripts.analysis.manager_llm_scopes report 'inplace_*.json' 'chips_*.json' --out llm_report.md

Answers are cached by prompt (--cache), so a run stopped by the provider's daily limit resumes where
it stopped. Needs GROQ_API_KEY (.env). Groq's free tier allows about 8,000 tokens a minute and
200,000 a day per model, shared with the live site's assistant when it is the same key. Rough cost
per gameweek: inplace 2 calls, ~4,000 tokens; run with transfers 1-2 calls, ~5,000-8,000 tokens.
"""
import argparse
import glob
import hashlib
import json
import os
import random
import re
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import httpx
import numpy as np
import pandas as pd

from scripts.analysis import manager_replay as rp
from services import fpl_manager as fm
from services import fpl_manager_planner as planner
from services import team_optimizer as opt

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"
SCOPES = ("plans", "chips", "transfers", "squad", "lineup", "armband")
VARIANTS: Dict[str, Tuple[str, ...]] = {
    "llm_armband": ("armband",),
    "llm_lineup": ("lineup",),
    "llm_team": ("lineup", "armband"),
    "llm_chips": ("chips",),
    "llm_plans": ("plans",),
    "llm_transfers": ("transfers",),
    "llm_squad": ("chips", "transfers", "squad"),
    "llm_all": ("chips", "transfers", "squad", "lineup", "armband"),
}
CHIP_NAMES = {"wildcard": "Wildcard", "freehit": "Free hit", "bboost": "Bench boost", "3xc": "Triple captain"}
CHIP_KEYS = {**{v.lower(): k for k, v in CHIP_NAMES.items()}, **{k: k for k in CHIP_NAMES},
             "wc": "wildcard", "fh": "freehit", "bb": "bboost", "tc": "3xc", "free_hit": "freehit",
             "bench_boost": "bboost", "triple_captain": "3xc", "triplecaptain": "3xc", "benchboost": "bboost"}
SQUAD_CHIPS = ("wildcard", "freehit")
OPTION_TEXT = {
    "plan": "the optimiser's best plan without a chip",
    "free_only": "the best plan without a points hit",
    "roll": "no transfer this gameweek (the free transfer is banked)",
}
CANDIDATES_PER_POSITION = {"GK": 6, "DEF": 14, "MID": 14, "FWD": 10}
CHEAP_PER_POSITION = 2


class BudgetExhausted(BaseException):
    """The provider's daily limit: stops the whole run (play_season catches Exception and would roll
    the team over instead). Rerun later; the cache replays the answers so far."""


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------- anonymising

class Codes:
    """Stable anonymous codes per season: players P100-P999, clubs Club A-Z (shuffled), and prices
    in budget units: FPL's prices times a hidden factor per season (0.75-1.3), since an absolute price
    alone names a player (a 13.8m midfielder is Salah). Ratios, and so every comparison, are kept.
    The same draws as scripts/analysis/manager_llm.py's Codes."""

    def __init__(self, season: str):
        rng = random.Random(f"codes-{season}")
        self._numbers = rng.sample(range(100, 1000), 900)
        self._letters = rng.sample([chr(ord("A") + i) for i in range(26)], 26)
        self.price_scale = rng.uniform(0.75, 1.3)
        self.players: Dict[int, str] = {}
        self.elements: Dict[str, int] = {}
        self.clubs: Dict[str, str] = {}

    def player(self, element: int) -> str:
        element = int(element)
        if element not in self.players:
            code = f"P{self._numbers[len(self.players) % 900]}"
            self.players[element], self.elements[code] = code, element
        return self.players[element]

    def price(self, tenths: int) -> str:
        return f"{tenths / 10 * self.price_scale:.1f}"

    def element(self, code: Any) -> Optional[int]:
        return self.elements.get(str(code).strip().upper()) if code is not None else None

    def club(self, team: str) -> str:
        if team not in self.clubs:
            self.clubs[team] = f"Club {self._letters[len(self.clubs) % 26]}"
        return self.clubs[team]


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
            if not self.window or sum(n for _, n in self.window) + need <= self.tpm:
                return
            time.sleep(max(1.0, 61 - (now - self.window[0][0])))

    def ask(self, system: str, prompt: str) -> Dict[str, Any]:
        key = hashlib.sha256(f"{self.model}|{self.effort}|{system}|{prompt}".encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        if not self.key:
            raise SystemExit("GROQ_API_KEY is not set")
        body = {"model": self.model, "reasoning_effort": self.effort, "max_completion_tokens": 6000,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
        need = (len(system) + len(prompt)) // 3 + 2000
        for attempt in range(8):
            self._pace(need)
            try:
                r = httpx.post(GROQ_URL, headers={"Authorization": f"Bearer {self.key}"}, json=body, timeout=180)
            except httpx.HTTPError as exc:
                log(f"    network error {exc}; retrying")
                time.sleep(10)
                continue
            if r.status_code == 429:
                text = r.text.lower()
                if "per day" in text or "(tpd)" in text or "(rpd)" in text:
                    raise BudgetExhausted(r.text[:300])
                wait = float(r.headers.get("retry-after") or 20)
                log(f"    rate limited; waiting {wait:.0f}s")
                time.sleep(wait + 1)
                continue
            if r.status_code >= 500:
                time.sleep(15)
                continue
            if r.status_code == 400 and attempt < 3:
                log(f"    the provider refused the answer ({r.text[:160]}); asking again")
                continue
            r.raise_for_status()
            data = r.json()
            used = int((data.get("usage") or {}).get("total_tokens") or need)
            self.window.append((time.time(), used))
            self.calls += 1
            self.tokens += used
            answer = {"content": data["choices"][0]["message"].get("content") or "", "tokens": used}
            self.cache[key] = answer
            tmp = self.cache_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.cache, f)
            os.replace(tmp, self.cache_path)
            return answer
        raise RuntimeError("the LLM didn't answer after 8 attempts")


def parse_answer(content: str) -> Dict[str, Any]:
    found = re.search(r"\{.*\}", content or "", re.S)
    for text in (content, found.group(0) if found else None):
        if text:
            try:
                out = json.loads(text)
                if isinstance(out, dict):
                    return out
            except json.JSONDecodeError:
                pass
    return {}


def chip_key(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in ("", "none", "null", "no", "no chip"):
        return None
    return CHIP_KEYS.get(text, CHIP_KEYS.get(text.replace(" ", "_"), text))


# ----------------------------------------------------------------------------- prompts

RULES = """You manage a Fantasy Premier League team for a whole season.
Rules: 15 players (2 GK, 5 DEF, 5 MID, 3 FWD), at most 3 per club, bought within the money available (bank plus what sold players raise). 11 start: 1 GK, 3-5 DEF, 2-5 MID, 1-3 FWD. If a starter doesn't play, the first substitute in bench order who played comes on (keeping a valid formation; the spare goalkeeper only for the goalkeeper). The captain scores double; if he doesn't play, the vice-captain does. 1 free transfer a week, unused ones bank up to 5, each extra transfer costs 4 points. Chips, one per gameweek, each usable once in its window: Wildcard (unlimited free transfers, permanent), Free hit (unlimited free transfers for this gameweek only, then the old squad returns), Bench boost (the 4 substitutes score too), Triple captain (the captain scores triple). A chip not played by the end of its window is lost.
Projections come from a points model: expected points per gameweek, already scaled by the chance of playing. "(2)" after a number marks a double gameweek (two matches), "(0)" a blank. Players and clubs are anonymous codes.
Answer with JSON only."""


def _fixture_counts(projections: pd.DataFrame, gws: Sequence[int]) -> Dict[int, Dict[int, int]]:
    proj = projections[projections["gameweek"].isin(gws)]
    counts: Dict[int, Dict[int, int]] = {}
    for e, g, f in zip(proj["element"].astype(int), proj["gameweek"].astype(int), proj["fixtures"]):
        counts.setdefault(e, {})[g] = counts.get(e, {}).get(g, 0) + int(f if pd.notna(f) else 1)
    return counts


class View:
    """How players are shown: codes, prices, flags and projections with fixture counts."""

    def __init__(self, pool: Sequence[planner.PoolPlayer], gws: Sequence[int], projections: pd.DataFrame,
                 codes: Codes):
        self.pool, self.gws, self.codes = list(pool), list(gws), codes
        self.by_el = {p.element: p for p in pool}
        self.fixtures = _fixture_counts(projections, gws)
        for p in self.pool:                           # codes in the pool's order
            codes.player(p.element)

    def code(self, element: int) -> str:
        return self.codes.player(element)

    def points(self, p: planner.PoolPlayer, start: int = 0) -> str:
        parts = []
        for t, gw in enumerate(self.gws):
            if t < start:
                continue
            n = self.fixtures.get(p.element, {}).get(gw, 0)
            parts.append(f"{p.points[t]:.1f}" + ("" if n == 1 else f"({n})"))
        return " | ".join(parts)

    def flag(self, p: planner.PoolPlayer) -> str:
        if p.status in ("a", ""):
            return ""
        return f", {planner.STATUS_WORDS.get(p.status, p.status)} {round(p.p_play * 100)}%"

    def line(self, p: planner.PoolPlayer) -> str:
        price = f"sells for {self.codes.price(p.sell)}" if p.owned else f"costs {self.codes.price(p.now_cost)}"
        return f"{self.code(p.element)} {p.position} {self.codes.club(p.team)} {price}{self.flag(p)}: {self.points(p)}"


def _header(gw: int, context: Dict[str, Any], codes: Codes, squad_level: bool = True) -> List[str]:
    lines = [f"Gameweek {gw} of 38."]
    if squad_level:
        lines.append(f"Bank {codes.price(context['bank'])} (prices in budget units), "
                     f"{context['free_transfers']} free transfer(s).")
        lines.append("Chips available now (last gameweek of the window): " + (", ".join(
            f"{CHIP_NAMES[c]} (GW{end})" for c, end in sorted(context["chips"].items(), key=lambda x: x[1] or 99))
            or "none") + ".")
        lines.append("Chips used: " + (", ".join(f"{CHIP_NAMES.get(c, c)} GW{g}" for c, g in context["chips_used"])
                                        or "none") + ".")
    if context.get("recent"):
        lines.append("Recent gameweeks (actual / projected points): " + ", ".join(
            f"GW{r['gameweek']} {r['points']}/{r['projected']:.0f}" for r in context["recent"]))
    return lines


def _moves(entry: Dict[str, Any], view: View) -> str:
    if entry.get("chip") == "freehit":
        return f"{len(entry['transfers'])} players swapped for this gameweek only"
    return "; ".join(f"{view.code(int(t['out']['element']))} -> {view.code(int(t['in']['element']))}"
                     for t in entry["transfers"]) or "none"


def _owned(pool: Sequence[planner.PoolPlayer]) -> List[planner.PoolPlayer]:
    return sorted((p for p in pool if p.owned), key=lambda p: (opt.POSITIONS.index(p.position), -p.points[0]))


def _incoming(options: Iterable[planner.PlanOption], view: View) -> List[int]:
    out: List[int] = []
    for o in options:
        for p in o.entry["squad"]:
            e = int(p["element"])
            if not view.by_el[e].owned and e not in out:
                out.append(e)
    return out


def _candidates(view: View, also: Iterable[int] = ()) -> List[planner.PoolPlayer]:
    """Players the LLM may buy: the best by decayed horizon points per position, a few cheap ones,
    and `also` (the optimiser's buys, so a hint never names a player the LLM can't see)."""
    shown: List[planner.PoolPlayer] = []
    for pos in opt.POSITIONS:
        mine = [p for p in view.pool if p.position == pos and not p.owned]
        best = sorted(mine, key=lambda p: (-p.value, p.now_cost, p.element))[:CANDIDATES_PER_POSITION[pos]]
        cheap = sorted((p for p in mine if p not in best), key=lambda p: (p.now_cost, -p.value, p.element))
        shown += best + cheap[:CHEAP_PER_POSITION]
    have = {p.element for p in shown}
    shown += [view.by_el[e] for e in also if e not in have and not view.by_el[e].owned]
    return sorted(shown, key=lambda p: (opt.POSITIONS.index(p.position), -p.value, p.now_cost))


def plans_prompt(options: Dict[str, planner.PlanOption], recommended: str, view: View,
                 context: Dict[str, Any]) -> Tuple[str, Dict[str, str]]:
    """The `plans` scope: pick one of the optimiser's alternatives. (prompt, letter -> option key)"""
    base = options["plan"]
    letters = {chr(ord("A") + i): key for i, key in enumerate(options)}
    lines = _header(view.gws[0], context, view.codes)
    lines += ["", f"Projections by gameweek (GW{view.gws[0]}-GW{view.gws[-1]}).", "Current squad:"]
    lines += ["  " + view.line(p) for p in _owned(view.pool)]
    incoming = _incoming(options.values(), view)
    if incoming:
        lines.append("Players the options buy:")
        lines += ["  " + view.line(view.by_el[e]) for e in incoming]
    lines += ["", "An optimiser maximises projected points over these gameweeks (later ones discounted 10% each). "
              "Its options (projected = XI + captain + chip - hits this gameweek; horizon value = its objective):"]
    for letter, key in letters.items():
        o = options[key]
        e = o.entry
        star = "  <- its chip rules' recommendation" if key == recommended else ""
        lines.append(f"[{letter}] {OPTION_TEXT.get(key) or 'the best plan playing ' + CHIP_NAMES[key] + ' now'}{star}")
        lines.append(f"    transfers: {_moves(e, view)}; hits {e['hits']} (-{e['hit_cost']})")
        lines.append(f"    projected this GW {e['projected_points']:.1f}; horizon value {o.objective:.1f} "
                     f"({o.objective - base.objective:+.1f} vs A)")
    lines += ["", 'Choose one option. JSON: {"option": "<letter>", "why": "<at most 30 words>"}']
    return "\n".join(lines), letters


def squad_prompt(scopes: frozenset, view: View, context: Dict[str, Any], options: Dict[str, planner.PlanOption],
                 recommended: str, fixed_chip: Optional[str], hints: bool) -> str:
    """The squad decision: chip (scope chips), transfers (scope transfers), the wildcard or free-hit
    squad (scope squad)."""
    base = options["plan"]
    lines = _header(view.gws[0], context, view.codes)
    lines += ["", f"Projections by gameweek (GW{view.gws[0]}-GW{view.gws[-1]}).", "Current squad:"]
    lines += ["  " + view.line(p) for p in _owned(view.pool)]
    if {"transfers", "squad"} & scopes:
        lines.append("Players you can buy:")
        lines += ["  " + view.line(p) for p in _candidates(view, _incoming(options.values(), view) if hints else ())]
    if hints:
        lines += ["", "An optimiser that maximises projected points over these gameweeks (later ones discounted "
                  "10% each) suggests the following; follow it or not, it can't judge how reliable the numbers are:"]
        lines.append(f"  without a chip: transfers {_moves(base.entry, view)}, hits {base.entry['hits']}; "
                     f"projected this GW {base.entry['projected_points']:.1f}")
        if "chips" in scopes:
            for chip in CHIP_NAMES:
                if chip in options:
                    o = options[chip]
                    lines.append(f"  {CHIP_NAMES[chip]} now: horizon value {o.objective - base.objective:+.1f} "
                                 f"against no chip, projected this GW {o.entry['projected_points']:.1f}")
            lines.append(f"  its chip rules would play: {CHIP_NAMES.get(recommended, 'no chip')}")
    lines.append("")
    fmt: Dict[str, Any] = {}
    if "chips" in scopes:
        lines.append("Decide whether to play one of the chips available now, or none.")
        fmt["chip"] = "<chip name or none>"
    else:
        lines.append(f"This gameweek's chip is already decided: {CHIP_NAMES.get(fixed_chip, 'none')}.")
    if "transfers" in scopes:
        lines.append("Choose this gameweek's transfers as pairs of the same position, sold -> bought (none is fine; "
                     "unused free transfers carry over).")
        fmt["transfers"] = [{"out": "<code>", "in": "<code>"}]
    if "squad" in scopes and ("chips" in scopes or fixed_chip in SQUAD_CHIPS):
        lines.append("If the chip is Wildcard or Free hit, give the full 15-player squad instead of transfers "
                     "(from the current squad and the players you can buy).")
        fmt["squad"] = ["<15 codes, only with Wildcard or Free hit>"]
    elif "chips" in scopes and "transfers" in scopes:
        lines.append("If you play Wildcard or Free hit, the optimiser builds that squad: give no transfers.")
    elif "chips" in scopes:
        lines.append("The optimiser makes the transfers for the chip you choose.")
    fmt["why"] = "<at most 40 words>"
    lines.append("JSON: " + json.dumps(fmt))
    return "\n".join(lines)


def team_prompt(scopes: frozenset, view: View, entry: Dict[str, Any], context: Dict[str, Any], hints: bool) -> str:
    """The team selection for one gameweek: XI and substitutes' order (scope lineup), armband (armband)."""
    chip = entry.get("chip")
    lines = _header(view.gws[0], context, view.codes, squad_level=False)
    lines.append(f"Chip this gameweek: {CHIP_NAMES.get(chip, 'none')}.")
    lines += ["", "Squad (projected points this gameweek; later gameweeks for reference):"]
    squad = [view.by_el[int(p["element"])] for p in entry["squad"]]
    for p in sorted(squad, key=lambda p: (opt.POSITIONS.index(p.position), -p.points[0])):
        n = view.fixtures.get(p.element, {}).get(view.gws[0], 0)
        later = view.points(p, start=1)
        lines.append(f"  {view.code(p.element)} {p.position} {view.codes.club(p.team)}: {p.points[0]:.1f} this GW, "
                     f"{n} match{'es' if n != 1 else ''}{view.flag(p)}" + (f"; later {later}" if later else ""))
    xi = [view.code(int(p["element"])) for p in entry["squad"] if p["role"] == "starter"]
    bench = [view.code(int(p["element"])) for p in sorted((p for p in entry["squad"] if p["role"] == "bench"),
                                                          key=lambda p: p.get("bench_order") or 9)]
    cap = next(view.code(int(p["element"])) for p in entry["squad"] if p["captain"])
    vice = next((view.code(int(p["element"])) for p in entry["squad"] if p["vice_captain"]), None)
    lines.append("")
    if "lineup" not in scopes:
        lines.append(f"The XI is decided: {' '.join(xi)}.")
    elif hints:
        lines.append(f"An optimiser that maximises projected points suggests XI {' '.join(xi)}, "
                     f"bench in order {' '.join(bench)}.")
    if "armband" in scopes and hints:
        lines.append(f"Its armband for {'that' if 'lineup' in scopes else 'this'} XI: captain {cap}, vice {vice}.")
    fmt: Dict[str, Any] = {}
    if "lineup" in scopes:
        lines.append("Pick the XI (1 GK, 3-5 DEF, 2-5 MID, 1-3 FWD) and the order of the 3 outfield substitutes "
                     "(the first comes on first); the spare goalkeeper sits on the bench.")
        fmt["xi"] = ["<11 codes>"]
        fmt["bench"] = ["<3 outfield codes, first substitute first>"]
    if "armband" in scopes:
        lines.append("Pick the captain and vice-captain, both in the XI.")
        fmt["captain"], fmt["vice"] = "<code>", "<code>"
    fmt["why"] = "<at most 30 words>"
    lines.append("JSON: " + json.dumps(fmt))
    return "\n".join(lines)


# ----------------------------------------------------------------------------- entries

def _candidate(p: planner.PoolPlayer) -> opt.Candidate:
    return opt.Candidate(id=str(p.element), position=p.position, team=p.team, points=float(p.points[0]),
                         cost=p.now_cost, p_play=p.p_play, opponents=p.opponents)


def relineup(entry: Dict[str, Any], starters: Sequence[int], bench_outfield: Sequence[int], captain: int,
             vice: Optional[int]) -> Dict[str, Any]:
    """`entry` with another XI, substitutes' order and armband (same squad, transfers and chip)."""
    starters, bench_outfield = [int(e) for e in starters], [int(e) for e in bench_outfield]
    order = {e: k for k, e in enumerate(bench_outfield, start=2)}
    squad = []
    for p in entry["squad"]:
        e = int(p["element"])
        role = "starter" if e in starters else "bench"
        bench_order = None if role == "starter" else (1 if p["position"] == "GK" else order[e])
        squad.append(dict(p, role=role, bench_order=bench_order, captain=e == captain,
                          vice_captain=vice is not None and e == vice))
    rank = {pos: i for i, pos in enumerate(opt.POSITIONS)}
    squad.sort(key=lambda p: (p["role"] != "starter", p["bench_order"] or 0, rank[p["position"]]))
    return dict(entry, squad=squad)


def lineup_problems(squad: Sequence[planner.PoolPlayer], xi: Sequence[int], bench: Sequence[int]) -> List[str]:
    """What's wrong with an XI and outfield bench order for this squad (empty: valid)."""
    pos = {p.element: p.position for p in squad}
    if any(e not in pos for e in list(xi) + list(bench)):
        return ["a player named isn't in the squad"]
    errors = []
    if len(xi) != 11 or len(set(xi)) != 11:
        errors.append(f"the XI must be 11 different players, not {len(xi)}")
    counts = {k: sum(pos[e] == k for e in set(xi)) for k in opt.POSITIONS}
    for k in opt.POSITIONS:
        if not opt.XI_MIN[k] <= counts[k] <= opt.XI_MAX[k]:
            errors.append(f"the XI has {counts[k]} {k} (allowed {opt.XI_MIN[k]}-{opt.XI_MAX[k]})")
    rest = [e for e in pos if e not in set(xi) and pos[e] != "GK"]
    if len(bench) != len(set(bench)) or sorted(bench) != sorted(rest):
        errors.append("the bench order must list exactly the 3 outfield players not in the XI")
    return errors


def squad_entry(state: Dict[str, Any], view: View, elements: Sequence[int], chip: Optional[str],
                gw: int, deadline: Optional[str], now, rules: fm.Rules, reason: str,
                prices: Dict[int, int]) -> Dict[str, Any]:
    """An entry for a 15-man squad the LLM chose, with the optimiser's XI, bench and armband (the
    team selection may change those). `prices`: today's price of every owned player (the current
    squad's; the projections' now_cost can differ). Raises ValueError for an impossible squad."""
    elements = [int(e) for e in elements]
    if len(elements) != 15 or len(set(elements)) != 15:
        raise ValueError(f"the squad must be 15 different players, not {len(set(elements))}")
    unknown = [e for e in elements if e not in view.by_el]
    if unknown:
        raise ValueError("unknown players " + ", ".join(view.code(e) for e in unknown))
    players = [view.by_el[e] for e in elements]
    counts = {k: sum(p.position == k for p in players) for k in opt.POSITIONS}
    if counts != opt.SQUAD_SIZE:
        raise ValueError(f"the squad must be 2 GK, 5 DEF, 5 MID, 3 FWD; it has {counts}")
    sel = opt.best_xi(_candidate(p) for p in players)
    starters = [int(c.id) for c in sel.starters]
    bench = [int(c.id) for c in opt.order_bench(_candidate(p) for p in players if p.element not in set(starters))]
    info = {p.element: {"name": p.name, "web_name": p.web_name, "position": p.position, "team": p.team,
                        "now_cost": prices.get(p.element, p.now_cost), "predicted_points": float(p.points[0])}
            for p in players}
    return fm.build_entry(state, gw, deadline, starters, bench, int(sel.captain.id),
                          int(sel.vice_captain.id) if sel.vice_captain else None, info, chip=chip, rules=rules,
                          reason=reason, model="llm", now=now)


def points_of(entry: Dict[str, Any], actual: Dict[int, Dict[str, int]]) -> int:
    return int(fm.score_entry(entry, actual, {"finished": True}, [], 0)["points"])


def _captain(entry) -> int:
    return next(int(p["element"]) for p in entry["squad"] if p["captain"])


def _xi(entry) -> List[int]:
    return sorted(int(p["element"]) for p in entry["squad"] if p["role"] == "starter")


def _bench_outfield(entry) -> List[int]:
    return [int(p["element"]) for p in sorted((p for p in entry["squad"] if p["role"] == "bench"
                                               and p["position"] != "GK"), key=lambda p: p["bench_order"])]


# ----------------------------------------------------------------------------- the decider

class Decider:
    """play_season's `decide`: the LLM makes the decisions in `scopes`, the optimiser the rest.
    inplace: plays the planner's entry and asks the team-selection questions alongside."""

    def __init__(self, llm: Groq, season: str, scopes: Iterable[str] = (), hints: bool = True,
                 rules: fm.Rules = fm.DEFAULT_RULES, inplace: bool = False):
        self.llm, self.codes, self.rules = llm, Codes(season), rules
        self.scopes, self.hints, self.inplace = frozenset(scopes), hints, inplace
        unknown = self.scopes - set(SCOPES)
        if unknown:
            raise ValueError(f"unknown scopes {sorted(unknown)}")
        if "plans" in self.scopes and {"chips", "transfers", "squad"} & self.scopes:
            raise ValueError("plans already covers chips and transfers; don't combine them")
        self.records: List[Dict[str, Any]] = []
        self.history: List[Dict[str, Any]] = []

    def _ask(self, prompt: str, check) -> Tuple[Dict[str, Any], Any, List[str], int]:
        """One question, with one repair round when `check(parsed) -> (result, problems)` finds problems.
        (the parsed answer, the result or None, problems, tokens)"""
        answer = self.llm.ask(RULES, prompt)
        tokens = int(answer.get("tokens") or 0)
        parsed = parse_answer(answer["content"])
        result, problems = check(parsed)
        if not problems:
            return parsed, result, [], tokens
        retry = (prompt + "\n\nYour previous answer was " + json.dumps(parsed)[:1500] + "\nIt is invalid: "
                 + "; ".join(problems)[:800] + "\nAnswer again, fixing that.")
        answer = self.llm.ask(RULES, retry)
        tokens += int(answer.get("tokens") or 0)
        parsed2 = parse_answer(answer["content"])
        result2, problems2 = check(parsed2)
        if not problems2:
            return parsed2, result2, [f"repaired: {'; '.join(problems)}"[:300]], tokens
        return parsed2, None, problems2, tokens

    def team(self, scopes: frozenset, view: View, entry: Dict[str, Any], context: Dict[str, Any]
             ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """`entry` with the LLM's XI / bench order / armband for `scopes` (lineup, armband)."""
        squad = [view.by_el[int(p["element"])] for p in entry["squad"]]
        xi0, bench0 = _xi(entry), _bench_outfield(entry)

        def check(parsed):
            xi, bench = xi0, bench0
            if "lineup" in scopes:
                xi = [self.codes.element(c) for c in parsed.get("xi") or []]
                bench = [self.codes.element(c) for c in parsed.get("bench") or []]
                if None in xi or None in bench:
                    return None, ["unknown player codes in xi or bench"]
                problems = lineup_problems(squad, xi, bench)
                if problems:
                    return None, problems
            if "armband" in scopes:
                cap, vice = self.codes.element(parsed.get("captain")), self.codes.element(parsed.get("vice"))
                if cap not in xi or vice not in xi or cap == vice:
                    return None, ["captain and vice must be two different players of the XI"]
            else:   # the optimiser's armband for this XI
                c, v = opt.pick_captains([_candidate(view.by_el[e]) for e in xi])
                cap, vice = int(c.id), (int(v.id) if v else None)
            return (xi, bench, cap, vice), []

        parsed, result, problems, tokens = self._ask(team_prompt(scopes, view, entry, context, self.hints), check)
        rec = {"why": parsed.get("why"), "problems": problems, "tokens": tokens}
        if result is None:
            rec["fallback"] = True
            return entry, rec
        return relineup(entry, *result), rec

    def squad(self, scopes: frozenset, view: View, options: Dict[str, planner.PlanOption], recommended: str,
              context: Dict[str, Any], state, gw, deadline, now) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """This gameweek's entry with the LLM's chip / transfers / squad for `scopes`."""
        fixed_chip = None if recommended == "plan" else recommended
        if "plans" in scopes:
            prompt, letters = plans_prompt(options, recommended, view, context)

            def check_plan(parsed):
                key = letters.get(str(parsed.get("option", "")).strip().strip("[]").upper())
                return (key, []) if key else (None, [f"unknown option {parsed.get('option')!r}"])

            parsed, key, problems, tokens = self._ask(prompt, check_plan)
            rec = {"why": parsed.get("why"), "problems": problems, "tokens": tokens, "option": key}
            if key is None:
                rec["fallback"], key = True, recommended
            return options[key].entry, rec

        needs_call = ("chips" in scopes or ("transfers" in scopes and fixed_chip not in SQUAD_CHIPS)
                      or ("squad" in scopes and fixed_chip in SQUAD_CHIPS))
        if not needs_call:
            return options[recommended].entry, {}
        owned = {p.element for p in view.pool if p.owned}
        prices = {e: p.now_cost for e, p in view.by_el.items() if not p.owned}
        prices.update({int(p["element"]): int(p["now_cost"]) for p in context["squad"]})
        can_buy = {p.element for p in _candidates(view, _incoming(options.values(), view) if self.hints else ())}

        def check(parsed):
            chip = chip_key(parsed.get("chip")) if "chips" in scopes else fixed_chip
            if chip is not None and chip not in context["chips"]:
                return None, [f"{parsed.get('chip')!r} isn't a chip you can play now"]
            if chip in SQUAD_CHIPS and "squad" not in scopes:
                return (chip, options[chip].entry), []
            if chip not in SQUAD_CHIPS and "transfers" not in scopes:
                return (chip, options[chip or "plan"].entry), []
            try:
                if chip in SQUAD_CHIPS:
                    elements = [self.codes.element(c) for c in parsed.get("squad") or []]
                    if not elements:
                        return None, [f"with {CHIP_NAMES[chip]} give the full 15-player squad"]
                    if None in elements:
                        return None, ["unknown player codes in the squad"]
                    bad = [view.code(e) for e in elements if e not in owned | can_buy]
                    if bad:
                        return None, [f"{', '.join(bad)} aren't players you were shown"]
                else:
                    moves = [m for m in parsed.get("transfers") or [] if isinstance(m, dict)]
                    outs = [self.codes.element(m.get("out")) for m in moves]
                    ins = [self.codes.element(m.get("in")) for m in moves]
                    if len(moves) != len(parsed.get("transfers") or []) or None in outs or None in ins:
                        return None, ['transfers must be {"out": code, "in": code} with codes you were shown']
                    if any(o not in owned for o in outs):
                        return None, ["a sold player isn't in the squad"]
                    if any(i not in can_buy for i in ins):
                        return None, ["a bought player isn't one of the players you can buy"]
                    if any(view.by_el[o].position != view.by_el[i].position for o, i in zip(outs, ins)):
                        return None, ["each transfer must swap players of the same position"]
                    if len(set(outs)) != len(outs) or len(set(ins)) != len(ins):
                        return None, ["a player is sold or bought twice"]
                    elements = [e for e in owned if e not in set(outs)] + ins
                entry = squad_entry(state, view, elements, chip, gw, deadline, now, self.rules,
                                    reason=f"LLM: {parsed.get('why', '')}"[:300], prices=prices)
            except (ValueError, opt.InfeasibleError) as exc:
                return None, [str(exc)]
            problems = fm.validate_entry(state, entry, self.rules, prices)
            return ((chip, entry), []) if not problems else (None, problems[:6])

        prompt = squad_prompt(scopes, view, context, options, recommended, fixed_chip, self.hints)
        parsed, result, problems, tokens = self._ask(prompt, check)
        rec = {"why": parsed.get("why"), "problems": problems, "tokens": tokens}
        if result is None:   # the optimiser's plan for the LLM's chip (the rules' when it named none it can play)
            chip = chip_key(parsed.get("chip")) if "chips" in scopes else fixed_chip
            rec["fallback"] = True
            key = "plan" if chip is None else (chip if chip in options else recommended)
            return options[key].entry, rec
        return result[1], rec

    def __call__(self, current, projections, rules, gw, chips, *, state, actual, horizon, season, deadline, now,
                 time_limit):
        recommended, options = planner.plan_options(current, projections, rules, gw, chips, horizon,
                                                    season=season, deadline=deadline, now=now,
                                                    time_limit=time_limit, all_chips="chips" in self.scopes)
        base = options["plan"]
        view = View(base.pool, base.gameweeks, projections, self.codes)
        context = {"bank": current["bank"], "free_transfers": current["free_transfers"], "chips": dict(chips),
                   "squad": current["squad"],
                   "chips_used": [(u.get("chip"), u.get("gameweek")) for u in state.get("chips_used") or []
                                  if isinstance(u, dict)],
                   "recent": self.history[-4:]}
        planner_entry = options[recommended].entry
        rec: Dict[str, Any] = {"gameweek": gw, "recommended": recommended,
                               "planner_points": points_of(planner_entry, actual)}
        if self.inplace:
            entry = planner_entry
            cap_entry, rec["armband"] = self.team(frozenset({"armband"}), view, entry, context)
            team_entry, rec["team"] = self.team(frozenset({"lineup", "armband"}), view, entry, context)
            xi = [int(p["element"]) for p in team_entry["squad"] if p["role"] == "starter"]
            c, v = opt.pick_captains([_candidate(view.by_el[e]) for e in xi])
            lineup_entry = relineup(team_entry, xi, _bench_outfield(team_entry), int(c.id), int(v.id) if v else None)
            rec["points"] = {"planner": rec["planner_points"], "armband": points_of(cap_entry, actual),
                             "lineup": points_of(lineup_entry, actual), "team": points_of(team_entry, actual)}
            rec["changed"] = {"captain": _captain(cap_entry) != _captain(entry),
                              "xi": _xi(team_entry) != _xi(entry),
                              "bench": _bench_outfield(team_entry) != _bench_outfield(entry),
                              "team_captain": _captain(team_entry) != _captain(entry)}
            log(f"    GW{gw}: planner {rec['points']['planner']}, armband {rec['points']['armband']}, "
                f"lineup {rec['points']['lineup']}, team {rec['points']['team']}")
        else:
            entry, rec["squad"] = self.squad(self.scopes, view, options, recommended, context, state, gw, deadline, now)
            team_scopes = self.scopes & {"lineup", "armband"}
            if team_scopes:
                entry, rec["team"] = self.team(frozenset(team_scopes), view, entry, context)
            rec["chip"], rec["transfers"], rec["hits"] = entry.get("chip"), entry.get("transfers_made"), entry.get("hits")
            rec["points"] = points_of(entry, actual)
            fallback = any((rec.get(k) or {}).get("fallback") for k in ("squad", "team"))
            log(f"    GW{gw}: rules {recommended} ({rec['planner_points']} pts), LLM chip {rec['chip']}, "
                f"{rec['transfers']} transfers: {rec['points']} pts" + (" FALLBACK" if fallback else ""))
        self.records.append(rec)
        self.history.append({"gameweek": gw, "points": points_of(entry, actual),
                             "projected": float(entry.get("projected_points") or 0.0)})
        return entry


# ----------------------------------------------------------------------------- commands

def _play(args, decider: Decider, label: str, default: bool) -> Dict[str, Any]:
    data = rp.load_projected(args.proj)
    if args.gws:     # a pilot: the start gameweek (the first squad) and the next --gws decided by the LLM
        data["summary"] = dict(data["summary"], gameweeks=[g for g in data["summary"]["gameweeks"]
                                                           if g <= args.start_gw + args.gws])
    out: Dict[str, Any] = {"season": data["season"], "start_gw": args.start_gw, "llm_model": args.model,
                           "effort": args.effort, "hints": not args.no_hints, "label": label,
                           "scopes": sorted(decider.scopes), "points_model": data["summary"]["model"]}
    try:
        out["llm"] = rp.play_season(data, "default", args.start_gw, time_limit=args.time_limit,
                                    decide=decider, label=label)
    except BudgetExhausted as exc:
        log(f"Stopped by the provider's daily limit after {decider.llm.calls} calls: {exc}. Rerun later to resume.")
        out["stopped"] = str(exc)
    out["decisions"] = decider.records
    out["calls"], out["tokens"] = decider.llm.calls, decider.llm.tokens
    if default and "stopped" not in out:
        out["default"] = rp.play_season(data, "default", args.start_gw, time_limit=args.time_limit)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=str)
    log(f"Wrote {args.out}: {decider.llm.calls} new calls, {decider.llm.tokens} tokens")
    return out


def cmd_inplace(args) -> None:
    data = rp.load_projected(args.proj)
    llm = Groq(args.model, args.cache, args.effort, args.tpm)
    _play(args, Decider(llm, data["season"], hints=not args.no_hints, inplace=True), "inplace",
          default=False)


def cmd_run(args) -> None:
    data = rp.load_projected(args.proj)
    scopes = VARIANTS[args.variant] if args.variant else tuple(s for s in args.scopes.split(",") if s)
    if not scopes:
        raise SystemExit("give --variant or --scopes")
    llm = Groq(args.model, args.cache, args.effort, args.tpm)
    label = args.variant or "llm_" + "+".join(scopes)
    _play(args, Decider(llm, data["season"], scopes, hints=not args.no_hints), label,
          default=not args.no_default)


# ----------------------------------------------------------------------------- report

def paired_ci(diffs: Sequence[float], n_boot: int = 2000, seed: int = 0) -> Tuple[float, float, float]:
    d = np.asarray(diffs, dtype=float)
    if not len(d):
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def report(runs: Sequence[Dict[str, Any]]) -> str:
    lines = ["# LLM decision-maker vs the planner", ""]
    inplace = [r for r in runs if r.get("label") == "inplace"]
    if inplace:
        recs = [d for r in inplace for d in r["decisions"] if "points" in d]
        lines += ["## Team selection on the planner's own path (exact: same squads)", "",
                  f"{len(inplace)} path(s), {len(recs)} gameweeks. The LLM's choice minus the planner's, in actual "
                  "points; 95% bootstrap CI over gameweeks.", "",
                  "| Decision | Gameweeks changed | Total vs planner | Per GW [95% CI] |", "|---|---|---|---|"]
        rows = (("armband", "Armband (planner's XI)", lambda c: c["captain"]),
                ("lineup", "XI and bench order (optimiser's armband)", lambda c: c["xi"] or c["bench"]),
                ("team", "XI, bench order and armband", lambda c: c["xi"] or c["bench"] or c["team_captain"]))
        for key, what, changed in rows:
            diffs = [d["points"][key] - d["points"]["planner"] for d in recs]
            m, lo, hi = paired_ci(diffs)
            lines.append(f"| {what} | {sum(1 for d in recs if changed(d['changed']))} | {sum(diffs):+d} "
                         f"| {m:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
        fb = sum(1 for d in recs for k in ("armband", "team") if (d.get(k) or {}).get("fallback"))
        lines += ["", f"Fallbacks (invalid twice, the planner's choice kept): {fb}.", ""]
    paths = [r for r in runs if r.get("label") != "inplace"]
    if paths:
        lines += ["## Whole paths (chips, transfers, squads)", "",
                  "| Variant | Season | Start | LLM | Planner | Per GW [95% CI] | Chips (LLM) | Chips (planner) "
                  "| Hits LLM/planner | Fallbacks |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in paths:
            if "llm" not in r or "default" not in r:
                lines.append(f"| {r['label']} | {r['season']} | {r['start_gw']} | incomplete | | | | | | |")
                continue
            a = {g["gameweek"]: g for g in r["llm"]["gameweeks"]}
            b = {g["gameweek"]: g for g in r["default"]["gameweeks"]}
            common = [g for g in a if g in b]
            m, lo, hi = paired_ci([a[g]["points"] - b[g]["points"] for g in common])

            def chips(gws):
                return ", ".join(f"{CHIP_NAMES[g['chip']]} {g['gameweek']}" for g in gws.values() if g["chip"]) or "-"

            fb = sum(1 for d in r["decisions"] for k in ("squad", "team") if (d.get(k) or {}).get("fallback"))
            lines.append(f"| {r['label']} | {r['season']} | {r['start_gw']}-{max(common)} | "
                         f"{sum(a[g]['points'] for g in common)} | {sum(b[g]['points'] for g in common)} | {m:+.2f} [{lo:+.2f}, {hi:+.2f}] | {chips(a)} | {chips(b)} | "
                         f"{sum(g['hits'] for g in a.values())}/{sum(g['hits'] for g in b.values())} | {fb} |")
        lines += ["", "A path's CI is over gameweeks and ignores that decisions carry over: a guide only."]
    models = sorted({f"{r['llm_model']} ({r['effort']}{', no hints' if not r.get('hints', True) else ''})" for r in runs})
    lines += ["", f"LLM: {', '.join(models)}; {sum(r.get('tokens') or 0 for r in runs):,} tokens in new calls."]
    return "\n".join(lines) + "\n"


def cmd_report(args) -> None:
    runs = []
    for pattern in args.files:
        for path in sorted(glob.glob(pattern)) or [pattern]:
            with open(path, encoding="utf-8") as f:
                runs.append(json.load(f))
    text = report(runs)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    print(text)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--proj", required=True, help="manager_replay project output prefix")
        p.add_argument("--start-gw", type=int, default=1)
        p.add_argument("--model", default=DEFAULT_MODEL)
        p.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
        p.add_argument("--tpm", type=int, default=8000, help="the provider's tokens-per-minute limit")
        p.add_argument("--cache", default="llm_scopes_cache.json")
        p.add_argument("--time-limit", type=float, default=planner.SOLVE_TIME_LIMIT)
        p.add_argument("--no-hints", action="store_true", help="hide the optimiser's suggestions from the LLM")
        p.add_argument("--gws", type=int, help="stop after this many gameweeks decided (a pilot)")
        p.add_argument("--out", required=True)

    p = sub.add_parser("inplace", help="XI, bench order and armband on the planner's own path (exact)")
    common(p)
    p.set_defaults(func=cmd_inplace)
    r = sub.add_parser("run", help="a whole path with the LLM deciding its scopes")
    common(r)
    r.add_argument("--variant", choices=sorted(VARIANTS))
    r.add_argument("--scopes", default="", help=f"comma-separated, of {', '.join(SCOPES)} (instead of --variant)")
    r.add_argument("--no-default", action="store_true", help="don't also play the planner alone on the same path")
    r.set_defaults(func=cmd_run)
    rep = sub.add_parser("report")
    rep.add_argument("files", nargs="+")
    rep.add_argument("--out")
    rep.set_defaults(func=cmd_report)
    args = ap.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
