"""
Experiment: a decision model for chip timing, in place of the planner's fixed thresholds.

The planner (services/fpl_manager_planner.py) plays a chip when its gain clears a hand-tuned threshold
(chip_decision: triple captain at a 9-point captain, bench boost at a 12-point bench, free hit at +12,
wildcard at +15 over the horizon), or when its window is closing. Here each half-season's chips are a
Markov decision problem:

  state        the gameweek and the chips still held in this half (a subset of the four)
  observation  each held chip's gain this gameweek: the planner's objective (discounted expected points
               over its horizon) with the chip minus without it
  action       play one chip, or none
  reward       the gain of the chip played

The value of holding each set of chips, V_t(S), comes from backward induction over the empirical
distribution of the gain vector at each gameweek, pooled over training seasons, with neighbouring
gameweeks (+-SMOOTH) pooled in:

  V_{end+1}(S) = 0       (a chip not played by the end of its window is lost)
  V_t(S) = mean over samples g of max(V_{t+1}(S), max_{c in S, g_c > 0} g_c + V_{t+1}(S - c))

and the policy plays chip c now when g_c + V_{t+1}(S - c) beats V_{t+1}(S) and every other chip. So
"worth kept" is V_{t+1}(S) - V_{t+1}(S - c): learned, falling as the window shortens, and higher while
other chips still compete for the remaining weeks. With --visible, the planner's own look-ahead is kept
as well: a triple captain or bench boost waits for a better gameweek already visible in the horizon.

    python -m scripts.analysis.chip_policy collect --proj proj_2024-25 --out chiplog_2024-25.json
    python -m scripts.analysis.chip_policy evaluate chiplog_*.json
    python -m scripts.analysis.chip_policy replay --proj proj_2024-25 --train chiplog_2022-23.json ... --out dp_2024-25.json

collect   plays the planner's own path through a season (the same decisions as planner.plan) and logs,
          every gameweek, each chip's gain as if all four were still held: projected (objective, and the
          rule's own units) and realized (what the chip's plan scored over the horizon against the plan
          without it, with the actual points; XI and captain, no auto-subs).
evaluate  leave one season out: the DP fitted on the other logs, the planner's rule and the hindsight
          oracle (the best weeks knowing the outcomes) each choose weeks on the held-out log, and their
          realized gains are summed. Off-path: it ignores how a chip changes the later squads, so it's a
          filter before replay.
replay    plays a season with the DP choosing the chips (fitted on --train logs, which must not include
          the season) and the planner doing everything else, against the planner alone.

No LLM and no model training: MILP solves only (about 10 minutes a season locally).
"""
import argparse
import itertools
import json
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from scripts.analysis import manager_replay as rp
from services import fpl_manager as fm
from services import fpl_manager_planner as planner

CHIPS = planner.CHIPS
HALVES = ((1, 19), (20, 38))
SMOOTH = 2


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def half_of(gw: int) -> int:
    return 0 if gw <= HALVES[0][1] else 1


# ----------------------------------------------------------------------------- collecting

def realized(pool, gws: Sequence[int], sol: planner.Solution, chip: Optional[str],
             actual: Dict[int, Dict[int, int]], hit_cost: int) -> List[int]:
    """Actual points of a solve's planned XI per horizon gameweek: starters, the captain once more
    (twice more with the triple captain in its week), the bench in a bench boost's week, minus hits.
    No auto-subs, so it is a like-for-like comparison of plans rather than a score."""
    out = []
    for k, gw in enumerate(gws):
        pts = actual.get(gw, {})
        starters = list(sol.starters[k])
        val = sum(pts.get(pool[i].element, 0) for i in starters)
        val += pts.get(pool[sol.captains[k]].element, 0) * (2 if chip == "3xc" and k == 0 else 1)
        if chip == "bboost" and k == 0:
            val += sum(pts.get(pool[i].element, 0) for i in sol.squads[k] if i not in set(starters))
        out.append(int(val - hit_cost * sol.hits[k]))
    return out


class Collector:
    """play_season's `decide`: the planner's decision (as planner.plan makes it), plus a log row per
    gameweek with every chip's gain as if all four were held in this half."""

    def __init__(self, data: Dict[str, Any], rules: fm.Rules = fm.DEFAULT_RULES):
        self.rules = rules
        self.actual = {int(g): dict(zip(d["element"].astype(int), d["points"].astype(int)))
                       for g, d in data["actual"].groupby("gameweek")}
        self.rows: List[Dict[str, Any]] = []

    def __call__(self, current, projections, rules, gw, chips, *, state, actual, horizon, season, deadline, now,
                 time_limit):
        held_all = fm.chip_deadlines(self.rules, [], gw)
        r, bank, ft, gws, pool, _ = planner._setup(current, projections, rules, gw, held_all, horizon)
        base = planner.solve_plan(pool, bank, ft, r, None, time_limit)
        sols = {c: planner.solve_plan(pool, bank, ft, r, c, time_limit) for c in CHIPS if c in held_all}
        windows = planner.chip_windows(chips, gw)
        options = {c: s for c, s in sols.items()
                   if c in windows and planner.chip_may_play(c, pool, gws, base, windows)}
        chip, why = planner.chip_decision(pool, gws, base, options, windows)
        sol = options[chip] if chip else base
        optimal = base.optimal and all(o.optimal for o in options.values())
        entry = planner._entry(pool, gws, sol, chip, why, r, bank, ft, optimal, season=season, gameweek=gw,
                               deadline=deadline, now=now, model=None)

        hit = int(r["hit_cost"])
        base_real = realized(pool, gws, base, None, self.actual, hit)
        windows_all = planner.chip_windows(held_all, gw)
        row = {"gameweek": gw, "gws": list(gws), "held": sorted(windows), "played": chip, "chips": {}}
        for c, s in sols.items():
            end = windows_all.get(c)
            later_t = [t for t in range(1, len(gws)) if end is None or gws[t] <= end]
            measure = {"3xc": planner._captain_points, "bboost": planner._bench_points}.get(c)
            if c == "3xc":
                rule_gain = float(pool[s.captains[0]].points[0])
            elif c == "bboost":
                rule_gain = planner._bench_points(pool, s, 0)
            elif c == "freehit":
                rule_gain = float(s.projected[0] - base.projected[0])
            else:
                rule_gain = float(s.objective - base.objective)
            real = realized(pool, gws, s, c, self.actual, hit)
            row["chips"][c] = {
                "gain": round(float(s.objective - base.objective), 3),
                "rule_gain": round(rule_gain, 3),
                "now0": round(float(measure(pool, base, 0)), 3) if measure else None,
                "later": round(max((float(measure(pool, base, t)) for t in later_t), default=0.0), 3) if measure else None,
                "double": bool(pool[s.captains[0]].fixtures >= 2) if c == "3xc" else False,
                "end": end,
                "within": bool(end is not None and end <= gws[-1]),
                "real_now": real[0] - base_real[0],
                "real_h": sum(real) - sum(base_real),
            }
        self.rows.append(row)
        log(f"    GW{gw}: played {chip}; gains " + ", ".join(f"{c} {v['gain']:+.1f}/{v['real_h']:+d}"
                                                          for c, v in row["chips"].items()))
        return entry


def cmd_collect(args) -> None:
    data = rp.load_projected(args.proj)
    col = Collector(data)
    res = rp.play_season(data, "default", 1, time_limit=args.time_limit, decide=col, label="collect")
    out = {"season": data["season"], "total": res["total"], "path": res["gameweeks"], "rows": col.rows,
           "chips_played": [(g["gameweek"], g["chip"]) for g in res["gameweeks"] if g["chip"]]}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=str)
    log(f"Wrote {args.out}: {len(col.rows)} gameweeks, planner total {res['total']}, chips {out['chips_played']}")


# ----------------------------------------------------------------------------- the decision model

def _subsets(chips: Iterable[str]) -> List[frozenset]:
    chips = list(chips)
    return [frozenset(s) for n in range(len(chips) + 1) for s in itertools.combinations(chips, n)]


class DPPolicy:
    """V[t][S] by backward induction per half; `samples[t]` the gain vectors pooled for gameweek t.
    A chip is only playable in gameweeks its window allows (the free hit and wildcard from GW2)."""

    def __init__(self, logs: Sequence[Dict[str, Any]], smooth: int = SMOOTH, key: str = "gain",
                 chips: Optional[Sequence[str]] = None, relative: bool = False, calibrate: bool = False,
                 real_key: str = "real_h"):
        if relative and calibrate:
            raise ValueError("relative and calibrate are separate experiments; pick one")
        self.smooth, self.key, self.relative, self.calibrate = smooth, key, relative, calibrate
        self.managed = tuple(c for c in CHIPS if chips is None or c in chips)   # the chips this model times
        managed = frozenset(self.managed)
        # relative: each training season's gains are rescaled to the average season's level (its mean
        # weekly sum of the managed chips' gains), so a season whose projections run low or high (a
        # scoring change the points model hasn't learned, such as 2025-26's defensive contributions)
        # doesn't move what a good week looks like. SeasonLevel does the same, causally, for the season
        # being played.
        levels = [float(np.mean([sum(float(r["chips"][c][key]) for c in self.managed if c in r["chips"])
                                 for r in lg["rows"]])) if lg["rows"] else 0.0 for lg in logs]
        positive = [lv for lv in levels if lv > 0]
        mean_level = float(np.mean(positive)) if positive else 1.0
        self.levels = dict(zip([lg.get("season") for lg in logs], levels))
        by_gw: Dict[int, List[Dict[str, float]]] = {}
        for lg, lv in zip(logs, levels):
            scale = mean_level / lv if relative and lv > 0 else 1.0
            for row in lg["rows"]:
                by_gw.setdefault(int(row["gameweek"]), []).append(
                    {c: float(v[key]) * scale for c, v in row["chips"].items()})
        self.by_gw = by_gw
        # calibrate: what a chip with this projected gain actually earned in the training seasons
        # (least squares of the realized gain over the horizon on the projected gain, per chip, the slope
        # kept >= 0). Playing and keeping are then both valued in expected real points: the projected
        # spikes the DP waits for are pulled back toward what such spikes returned, instead of the
        # maximum over noisy projections setting what keeping a chip is worth.
        self.calib: Dict[str, Tuple[float, float]] = {}
        if calibrate:
            for c in self.managed:
                xs, ys = [], []
                for lg in logs:
                    for row in lg["rows"]:
                        v = row["chips"].get(c) or {}
                        if v.get(key) is not None and v.get(real_key) is not None:
                            xs.append(float(v[key]))
                            ys.append(float(v[real_key]))
                if len(xs) >= 3 and np.var(xs) > 0:
                    slope = max(float(np.cov(xs, ys, bias=True)[0, 1] / np.var(xs)), 0.0)
                    self.calib[c] = (float(np.mean(ys)) - slope * float(np.mean(xs)), slope)
        # what each chip gains in an average season at each gameweek (+-smooth): SeasonLevel's yardstick
        self.mean_gain: Dict[int, Dict[str, float]] = {}
        for t in range(1, 39):
            lo, hi = HALVES[half_of(t)]
            pooled = [g for d in range(-smooth, smooth + 1) if lo <= t + d <= hi for g in by_gw.get(t + d, [])]
            self.mean_gain[t] = {c: float(np.mean([g.get(c, 0.0) for g in pooled])) if pooled else 0.0
                                 for c in self.managed}
        self.V: Dict[int, Dict[frozenset, float]] = {}
        for lo, hi in HALVES:
            self.V[hi + 1] = {s: 0.0 for s in _subsets(self.managed)}
            for t in range(hi, lo - 1, -1):
                samples = [g for d in range(-smooth, smooth + 1) if lo <= t + d <= hi
                           for g in by_gw.get(t + d, [])]
                nxt = self.V[t + 1]
                vt = {}
                for s in _subsets(self.managed):
                    if not samples:
                        vt[s] = nxt[s]
                        continue
                    total = 0.0
                    for g in samples:
                        best = nxt[s]
                        for c in s & managed:
                            if g.get(c, 0.0) > 0 and planner_window_open(c, t):
                                best = max(best, self.value(c, g[c]) + nxt[s - {c}])
                        total += best
                    vt[s] = total / len(samples)
                self.V[t] = vt

    def value(self, chip: str, gain: float) -> float:
        """What playing `chip` is worth when its projected gain is `gain`: the gain itself, or with
        calibrate what such a projection earned in the training seasons."""
        if chip in self.calib:
            a, b = self.calib[chip]
            return a + b * gain
        return gain

    def keep_value(self, gw: int, held: Iterable[str], chip: str) -> float:
        """What holding `chip` is worth at the end of `gw`: V_{gw+1}(S) - V_{gw+1}(S - chip)."""
        s = frozenset(held) & frozenset(self.managed)
        if chip not in s or half_of(gw + 1) != half_of(gw):
            return 0.0
        nxt = self.V.get(gw + 1) or {x: 0.0 for x in _subsets(self.managed)}
        return nxt[s] - nxt[s - {chip}]

    def choose(self, gw: int, held: Iterable[str], gains: Dict[str, float],
               visible: Optional[Dict[str, Dict[str, Any]]] = None) -> Optional[str]:
        """The chip to play this gameweek (None: wait). visible: per chip the log's look-ahead fields
        (now0, later, end, within); a triple captain or bench boost then waits when a later visible
        gameweek of its window is better, unless this is its last chance by the values."""
        s = frozenset(held) & frozenset(self.managed)
        nxt = self.V.get(gw + 1) if half_of(gw + 1) == half_of(gw) else None
        nxt = nxt or {x: 0.0 for x in _subsets(self.managed)}
        best, choice = nxt[s], None
        for c in sorted(s, key=CHIPS.index):
            g = gains.get(c)
            if g is None or g <= 0 or not planner_window_open(c, gw):
                continue
            if visible and c in ("3xc", "bboost"):
                v = visible.get(c) or {}
                if v.get("later") is not None and v.get("now0") is not None and v["later"] > v["now0"] \
                        and self.keep_value(gw, s, c) > 0:
                    continue
            v = self.value(c, g)
            if v + nxt[s - {c}] > best + 1e-9:
                best, choice = v + nxt[s - {c}], c
        return choice


class SeasonLevel:
    """How this season's projected chip gains compare with the training seasons' (DPPolicy.mean_gain),
    from the gameweeks played so far: the sum of observed gains over the sum of the average season's
    gains at the same gameweeks, shrunk toward 1 with PRIOR_WEEKS weeks of weight and kept within
    [LOW, HIGH]. Causal: only gains seen up to now count."""

    PRIOR_WEEKS = 6
    LOW, HIGH = 0.5, 2.0

    def __init__(self, policy: "DPPolicy"):
        self.policy = policy
        self.weeks = 0
        self.observed = 0.0
        self.expected = 0.0

    def update(self, gw: int, gains: Dict[str, float]) -> None:
        ref = self.policy.mean_gain.get(gw, {})
        seen = [c for c in self.policy.managed if c in gains and ref.get(c, 0.0) > 0]
        if not seen:
            return
        self.weeks += 1
        self.observed += sum(max(gains[c], 0.0) for c in seen)
        self.expected += sum(ref[c] for c in seen)

    def factor(self) -> float:
        if self.weeks == 0 or self.expected <= 0:
            return 1.0
        ratio = self.observed / self.expected
        shrunk = (self.PRIOR_WEEKS + self.weeks * ratio) / (self.PRIOR_WEEKS + self.weeks)
        return float(min(max(shrunk, self.LOW), self.HIGH))


def hybrid_choice(policy: "DPPolicy", pool, gws: Sequence[int], base: planner.Solution,
                  sols: Dict[str, planner.Solution], windows: Dict[str, Optional[int]], gw: int,
                  visible: Optional[Dict[str, Dict[str, Any]]] = None, scale: float = 1.0) -> Optional[str]:
    """This gameweek's chip when the model times only policy.managed: the planner's rule decides the
    others (it plays one of them first, if it would), then the model chooses among its own chips.
    scale: SeasonLevel's factor; the model's chips' gains are divided by it (relative policies)."""
    others = {c: s for c, s in sols.items() if c not in policy.managed and c in windows
              and planner.chip_may_play(c, pool, gws, base, windows)}
    if others:
        rule_pick, _ = planner.chip_decision(pool, gws, base, others, windows)
        if rule_pick:
            return rule_pick
    gains = {c: float(s.objective - base.objective) / (scale if c in policy.managed else 1.0)
             for c, s in sols.items() if c in windows}
    return policy.choose(gw, list(windows), gains, visible)


def planner_window_open(chip: str, gw: int) -> bool:
    """The free hit and wildcard can't be played in GW1 (FPL's rules: their first window starts at GW2)."""
    return not (chip in ("wildcard", "freehit") and gw < 2)


# ----------------------------------------------------------------------------- evaluating on logs

def rule_choice(gw: int, held: Iterable[str], chips: Dict[str, Dict[str, Any]],
                among: Optional[Iterable[str]] = None) -> Optional[str]:
    """planner.chip_decision on a log row, for a hypothetical set of held chips: qualifying by the
    thresholds (3xc/bboost only when this gameweek's measure is the best visible), or forced when the
    window is closing or crowded, and of those the largest gain. among: only these chips may be
    picked (crowding still counts every held chip), as hybrid_choice asks the rule for the others."""
    held = [c for c in held if c in chips]
    allowed = set(held if among is None else among)
    cands = []
    for c in held:
        if c not in allowed:
            continue
        v = chips[c]
        if v["gain"] <= 1e-6:
            continue
        end = v["end"]
        crowded = end is not None and end - gw + 1 <= sum(1 for x in held if chips[x]["end"] is not None
                                                          and chips[x]["end"] <= end)
        ok = False
        if c in ("3xc", "bboost"):
            best_now = v["now0"] >= v["later"]
            if c == "3xc":
                pts = v["rule_gain"]
                ok = best_now and (pts >= planner.TRIPLE_CAPTAIN_MIN_POINTS
                                   or v["double"] and pts >= planner.TRIPLE_CAPTAIN_DOUBLE_MIN_POINTS)
            else:
                ok = best_now and v["rule_gain"] >= planner.BENCH_BOOST_MIN_POINTS
            ok = ok or (v["within"] and best_now) or crowded
        elif c == "freehit":
            ok = v["rule_gain"] >= planner.FREE_HIT_MIN_GAIN or (
                v["rule_gain"] > 0 and (end is not None and gw > end - planner.FREE_HIT_LATE_GWS or crowded))
        else:
            ok = v["gain"] >= planner.WILDCARD_MIN_GAIN or (end is not None and gw > end - planner.WILDCARD_LATE_GWS) \
                or crowded
        if ok:
            cands.append((-v["gain"], CHIPS.index(c), c))
    return min(cands)[2] if cands else None


def simulate(log_: Dict[str, Any], choose) -> Dict[str, Any]:
    """Walk a season log with a chooser(gw, held, row) -> chip or None, all four chips held at the start
    of each half; returns the weeks and the realized gains (horizon and this gameweek)."""
    picks, real_h, real_now = [], 0, 0
    held, half = set(), None
    for row in log_["rows"]:
        gw = int(row["gameweek"])
        if gw < 2:
            continue
        if half_of(gw) != half:              # a new half: its four chips
            half, held = half_of(gw), set(CHIPS)
        c = choose(gw, sorted(held), row)
        if c is not None and c in held and c in row["chips"]:
            held.discard(c)
            picks.append((gw, c))
            real_h += row["chips"][c]["real_h"]
            real_now += row["chips"][c]["real_now"]
    return {"picks": picks, "real_h": real_h, "real_now": real_now}


def oracle(log_: Dict[str, Any], key: str = "real_h") -> Dict[str, Any]:
    """The best weeks for the chips in each half knowing the outcomes: one chip a gameweek, each once,
    only positive gains (the upper bound of any timing on this path)."""
    picks, total = [], 0
    for lo, hi in HALVES:
        rows = [r for r in log_["rows"] if lo <= int(r["gameweek"]) <= hi and int(r["gameweek"]) >= 2]
        best: Dict[frozenset, Tuple[float, List[Tuple[int, str]]]] = {frozenset(): (0.0, [])}
        for r in rows:
            gw = int(r["gameweek"])
            new = dict(best)
            for used, (val, path) in best.items():
                for c in CHIPS:
                    if c in used or c not in r["chips"] or r["chips"][c][key] <= 0:
                        continue
                    cand = (val + r["chips"][c][key], path + [(gw, c)])
                    k = used | {c}
                    if k not in new or cand[0] > new[k][0]:
                        new[k] = cand
            best = new
        val, path = max(best.values(), key=lambda x: x[0])
        picks += path
        total += val
    return {"picks": sorted(picks), "real_h": int(total)}


def cmd_evaluate(args) -> None:
    logs = []
    for path in args.logs:
        with open(path, encoding="utf-8") as f:
            logs.append(json.load(f))
    print(f"{'season':8s} {'rule':>6s} {'dp':>6s} {'dp+vis':>7s} {'oracle':>7s}   (realized gain of the chips over each "
          f"one's horizon, summed; off-path)")
    tot = {"rule": 0, "dp": 0, "dpv": 0, "oracle": 0}
    for i, held_out in enumerate(logs):
        train = [lg for j, lg in enumerate(logs) if j != i]
        dp = DPPolicy(train, smooth=args.smooth)
        rule = simulate(held_out, lambda gw, held, row: rule_choice(gw, held, row["chips"]))
        dps = simulate(held_out, lambda gw, held, row: dp.choose(gw, held, {c: v["gain"] for c, v in row["chips"].items()}))
        dpv = simulate(held_out, lambda gw, held, row: dp.choose(gw, held, {c: v["gain"] for c, v in row["chips"].items()},
                                                               visible=row["chips"]))
        orc = oracle(held_out)
        for k, v in (("rule", rule), ("dp", dps), ("dpv", dpv), ("oracle", orc)):
            tot[k] += v["real_h"]
        print(f"{held_out['season']:8s} {rule['real_h']:6d} {dps['real_h']:6d} {dpv['real_h']:7d} {orc['real_h']:7d}")
        print(f"   rule   {rule['picks']}")
        print(f"   dp     {dps['picks']}")
        print(f"   dp+vis {dpv['picks']}")
        print(f"   oracle {orc['picks']}")
        print(f"   path   {held_out['chips_played']}")
    print(f"{'total':8s} {tot['rule']:6d} {tot['dp']:6d} {tot['dpv']:7d} {tot['oracle']:7d}")
    if args.values:
        dp = DPPolicy(logs, smooth=args.smooth)
        print("\nWorth kept with all four held (fitted on every log): gameweek: wildcard freehit bboost 3xc")
        for gw in list(range(2, 20)) + list(range(20, 39)):
            print(f"  GW{gw:2d}: " + " ".join(f"{dp.keep_value(gw, CHIPS, c):5.1f}" for c in CHIPS))


# ----------------------------------------------------------------------------- replaying

class DPDecider:
    """play_season's `decide`: the planner's solves, with the DP choosing the chip."""

    def __init__(self, policy: DPPolicy, visible: bool = False):
        self.policy, self.visible = policy, visible
        self.level = SeasonLevel(policy) if policy.relative else None
        self.records: List[Dict[str, Any]] = []

    def __call__(self, current, projections, rules, gw, chips, *, state, actual, horizon, season, deadline, now,
                 time_limit):
        r, bank, ft, gws, pool, windows = planner._setup(current, projections, rules, gw, chips, horizon)
        base = planner.solve_plan(pool, bank, ft, r, None, time_limit)
        sols = {c: planner.solve_plan(pool, bank, ft, r, c, time_limit) for c in CHIPS if c in windows}
        gains = {c: float(s.objective - base.objective) for c, s in sols.items()}
        visible = None
        if self.visible:
            visible = {}
            for c in ("3xc", "bboost"):
                if c not in sols:
                    continue
                measure = planner._captain_points if c == "3xc" else planner._bench_points
                end = windows.get(c)
                later_t = [t for t in range(1, len(gws)) if end is None or gws[t] <= end]
                visible[c] = {"now0": float(measure(pool, base, 0)),
                              "later": max((float(measure(pool, base, t)) for t in later_t), default=0.0)}
        scale = 1.0
        if self.level is not None:
            self.level.update(gw, gains)
            scale = self.level.factor()
        chip = hybrid_choice(self.policy, pool, gws, base, sols, windows, gw, visible, scale=scale)
        rule_opts = {c: s for c, s in sols.items() if planner.chip_may_play(c, pool, gws, base, windows)}
        rule_chip, _ = planner.chip_decision(pool, gws, base, rule_opts, windows)
        sol = sols[chip] if chip else base
        why = (f"DP: {chip} gains {gains[chip]:+.1f}, worth kept "
               f"{self.policy.keep_value(gw, windows, chip):.1f}") if chip else ""
        optimal = base.optimal and all(o.optimal for o in sols.values())
        entry = planner._entry(pool, gws, sol, chip, why, r, bank, ft, optimal, season=season, gameweek=gw,
                               deadline=deadline, now=now, model=None)
        self.records.append({"gameweek": gw, "held": sorted(windows), "gains": {c: round(g, 2) for c, g in gains.items()},
                             "keep": {c: round(self.policy.keep_value(gw, windows, c), 2) for c in windows},
                             "dp": chip, "rule": rule_chip, "scale": round(scale, 3)})
        if chip or rule_chip:
            log(f"    GW{gw}: DP {chip}, rule {rule_chip}; gains {self.records[-1]['gains']}, keep {self.records[-1]['keep']}"
                + (f", season level {scale:.2f}" if self.level is not None else ""))
        return entry


def parse_set(items: Sequence[str]) -> Dict[str, Any]:
    """--set KEY=VALUE pairs for planner constants (services/fpl_manager_planner), numbers only."""
    out: Dict[str, Any] = {}
    for item in items or []:
        key, _, value = item.partition("=")
        key = key.strip()
        if not hasattr(planner, key):
            raise SystemExit(f"--set {key}: the planner has no such constant")
        num = float(value)
        out[key] = int(num) if isinstance(getattr(planner, key), int) and num.is_integer() else num
    return out


def cmd_replay(args) -> None:
    data = rp.load_projected(args.proj)
    overrides = parse_set(args.set)
    logs = []
    for path in args.train:
        with open(path, encoding="utf-8") as f:
            lg = json.load(f)
        if lg["season"] == data["season"]:
            raise SystemExit(f"--train includes {lg['season']}, the season being replayed")
        logs.append(lg)
    managed = [c.strip() for c in args.chips.split(",") if c.strip()] if args.chips else None
    policy = DPPolicy(logs, smooth=args.smooth, chips=managed, relative=args.relative, calibrate=args.calibrate)
    if policy.calib:
        log("calibration (realized = a + b x projected): "
            + ", ".join(f"{c} a={a:+.2f} b={b:.2f}" for c, (a, b) in policy.calib.items()))
    decider = DPDecider(policy, visible=args.visible)
    label = ("dp_chips" + ("_vis" if args.visible else "") + ("_rel" if args.relative else "") + ("_cal" if args.calibrate else "")
             + (f"_{'_'.join(policy.managed)}" if managed else ""))
    if overrides:
        label += "_set"
        log(f"planner constants for the model's path (the planner alone keeps its own): {overrides}")
    t0 = time.time()
    with rp.planner_constants(overrides):
        res = rp.play_season(data, "default", args.start_gw, time_limit=args.time_limit, decide=decider, label=label)
    out = {"season": data["season"], "start_gw": args.start_gw, "train": [lg["season"] for lg in logs],
           "smooth": args.smooth, "visible": args.visible, "relative": args.relative, "calibrate": args.calibrate,
           "calibration": {c: list(v) for c, v in policy.calib.items()}, "planner_set": overrides,
           "train_levels": policy.levels, "managed": list(policy.managed), "dp": res,
           "decisions": decider.records}
    if args.default:
        with open(args.default, encoding="utf-8") as f:
            d = json.load(f)
        if "path" in d and "gameweeks" not in d:      # a collect log: the planner's own path
            d = {"season": d["season"], "variant": "default", "start_gw": 1, "total": d["total"], "gameweeks": d["path"]}
        out["default"] = d
    elif not args.no_default:
        out["default"] = rp.play_season(data, "default", args.start_gw, time_limit=args.time_limit)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=str)
    d = out.get("default")
    log(f"Wrote {args.out} in {time.time() - t0:.0f}s: DP {res['total']}" + (f" vs planner {d['total']} "
        f"({res['total'] - d['total']:+d})" if d else "") + f"; DP chips "
        f"{[(g['gameweek'], g['chip']) for g in res['gameweeks'] if g['chip']]}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--proj", required=True)
    c.add_argument("--time-limit", type=float, default=planner.SOLVE_TIME_LIMIT)
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_collect)
    e = sub.add_parser("evaluate")
    e.add_argument("logs", nargs="+")
    e.add_argument("--smooth", type=int, default=SMOOTH)
    e.add_argument("--values", action="store_true", help="also print the worth-kept table fitted on every log")
    e.set_defaults(func=cmd_evaluate)
    r = sub.add_parser("replay")
    r.add_argument("--proj", required=True)
    r.add_argument("--train", nargs="+", required=True, help="collect logs of other seasons")
    r.add_argument("--start-gw", type=int, default=1)
    r.add_argument("--smooth", type=int, default=SMOOTH)
    r.add_argument("--visible", action="store_true")
    r.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="a planner constant for the model's path only (repeatable), e.g. --set TRANSFER_MARGIN=0.5")
    r.add_argument("--calibrate", action="store_true",
                   help="value playing and keeping chips by what such projected gains earned in the training seasons")
    r.add_argument("--relative", action="store_true",
                   help="judge gains against each season's own level (SeasonLevel), not the training seasons'")
    r.add_argument("--chips", default="", help="comma-separated chips the model times (default all); the planner's "
                                                 "rule keeps the others, e.g. --chips freehit,bboost,3xc")
    r.add_argument("--time-limit", type=float, default=planner.SOLVE_TIME_LIMIT)
    r.add_argument("--default", help="the planner alone on this season (a play_season JSON or this season's collect log; skips replaying it)")
    r.add_argument("--no-default", action="store_true")
    r.add_argument("--out", required=True)
    r.set_defaults(func=cmd_replay)
    args = ap.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
