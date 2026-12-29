"""
Team-of-the-week selection: pure functions, no Neo4j or file IO.

  best_xi(pool)       best valid starting XI by points (no budget, no club limit), like
                      FPL's Dream Team. Exact greedy: take each position's minimum, then
                      fill the remaining slots with the best players left under the caps.
  best_squad(pool)    full 15-man FPL squad (2 GK, 5 DEF, 5 MID, 3 FWD) within a budget and
                      a per-club limit. Exact, via scipy's MILP solver (HiGHS). It maximises
                      the expected squad score: the XI's points, the captain's points again,
                      and each bench player's points weighted by how often that bench slot
                      comes on (BENCH_WEIGHTS). So spare cash buys a bench that plays, and
                      a little XI value is traded for a much better first substitute.
  pick_captains(xi)   captain and vice-captain by expected captain bonus. FPL doubles the
                      vice when the captain doesn't play, so a flagged player can be the
                      better captain if a nailed one backs him up (see the function and
                      CAPTAIN_COVER).
  apply_auto_subs()   FPL's automatic substitutions, for scoring a squad after the gameweek
                      (services/model_review, scripts/analysis/ml_backtest).

Costs are integers in FPL tenths (156 = 15.6m). Ties are deterministic: the pool is
sorted before solving and every ordering ends on the candidate id.
"""
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ml.snapshots import DOUBT_POINTS

POSITIONS: Tuple[str, ...] = ("GK", "DEF", "MID", "FWD")
SQUAD_SIZE: Dict[str, int] = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
XI_MIN: Dict[str, int] = {"GK": 1, "DEF": 3, "MID": 2, "FWD": 1}
XI_MAX: Dict[str, int] = {"GK": 1, "DEF": 5, "MID": 5, "FWD": 3}
XI_SIZE = 11
DEFAULT_BUDGET = 1000      # tenths: 100.0m
DEFAULT_MAX_PER_CLUB = 3

# Share of a bench player's predicted points expected to count, by bench slot. A player
# who played 60+ minutes in each of his last two matches still gets no minutes in about
# 7% of the next ones (2024-25 to 2026-27 FPL data), so with ten outfield starters the
# first outfield substitute comes on about half the time, the second about one week in
# seven and the third rarely; a goalkeeper is almost never replaced.
BENCH_WEIGHTS: Tuple[float, float, float] = (0.5, 0.15, 0.05)   # outfield subs 1, 2, 3
BENCH_GK_WEIGHT = 0.05


class InfeasibleError(ValueError):
    """The pool can't fill a valid team under the constraints."""


class SolveTimeLimit(InfeasibleError):
    """The solver hit its time limit before finding any valid squad."""


# XI shapes (DEF-MID-FWD) a request can fix in best_squad; None leaves the choice to the solver.
# parse_formation accepts any valid FPL formation, so this is only the list the site offers.
FORMATIONS: Tuple[str, ...] = ("3-4-3", "3-5-2", "4-4-2", "4-3-3", "4-5-1", "5-3-2", "5-4-1")


def parse_formation(text: str) -> Dict[str, int]:
    """"4-4-2" -> {"GK": 1, "DEF": 4, "MID": 4, "FWD": 2}. ValueError when it isn't a valid
    FPL formation (3-5 DEF, 2-5 MID, 1-3 FWD, ten outfield players)."""
    try:
        d, m, f = (int(x) for x in str(text).strip().split("-"))
    except ValueError:
        raise ValueError(f"Unknown formation {text!r}") from None
    counts = {"GK": 1, "DEF": d, "MID": m, "FWD": f}
    if sum(counts.values()) != XI_SIZE or any(not XI_MIN[p] <= counts[p] <= XI_MAX[p] for p in POSITIONS):
        raise ValueError(f"Unknown formation {text!r}")
    return counts


@dataclass(frozen=True)
class Candidate:
    id: str            # unique key (player name)
    position: str      # GK / DEF / MID / FWD
    team: str
    points: float      # expected points, already scaled by p_play
    cost: int = 0      # FPL tenths
    p_play: float = 1.0                # chance he plays (FPL's flag); only used for the captaincy
    opponents: Tuple[str, ...] = ()    # clubs he faces this gameweek, to tell fixtures apart


@dataclass
class Selection:
    starters: List[Candidate]          # GK, DEF, MID, FWD; points desc within a position
    bench: List[Candidate]             # GK first, then outfield by points desc
    captain: Candidate
    vice_captain: Optional[Candidate]
    optimal: bool = True               # False when best_squad's time limit stopped the search early

    @property
    def formation(self) -> str:
        return formation(self.starters)


# ------------------------------------------------------------------ ordering helpers

def _rank_key(c: Candidate) -> Tuple[float, str]:
    return (-c.points, c.id)


def order_starters(players: Iterable[Candidate]) -> List[Candidate]:
    return sorted(players, key=lambda c: (POSITIONS.index(c.position), -c.points, c.id))


def order_bench(players: Iterable[Candidate]) -> List[Candidate]:
    """FPL bench order: the goalkeeper first, then outfield players by points."""
    return sorted(players, key=lambda c: (c.position != "GK", -c.points, c.id))


def formation(starters: Sequence[Candidate]) -> str:
    counts = {p: 0 for p in POSITIONS}
    for c in starters:
        counts[c.position] += 1
    return "-".join(str(counts[p]) for p in ("DEF", "MID", "FWD"))


def same_fixture(a: Candidate, b: Candidate) -> bool:
    return a.team == b.team or b.team in a.opponents or a.team in b.opponents


# How the armband reads a doubtful captain's chance of playing. "fitted" (since 2026-11-24): the
# chance his points already assume, ml.snapshots.DOUBT_POINTS (0.61 / 0.77 / 0.91 at FPL's 25 / 50 /
# 75%), so a player whose points were cut by 9% misses about 9% of the time. "chance": FPL's chance
# itself, as before. That counted a doubt twice in a flagged captain's favour: his points were cut
# 9%, yet the vice was credited with stepping in 25% of the time, so a 75% player at 5.4 beat a fit
# one at 6.6 (5.4 + 0.25 x 6.6 = 7.0). In the 2024-25 replay the ML manager captained a 75% player in
# 3 gameweeks; each played and scored 2.
CAPTAIN_COVER = "fitted"


def play_probability(chance: float) -> float:
    """The chance a player plays as the armband counts it (CAPTAIN_COVER), from FPL's chance on a
    0..1 scale (Candidate.p_play): 0 and 1 unchanged, a doubt the fitted DOUBT_POINTS factor,
    interpolated between FPL's 25/50/75% steps like ml.snapshots.points_factor."""
    chance = min(max(float(chance), 0.0), 1.0)
    if CAPTAIN_COVER == "chance":
        return chance
    xs = [0.0] + sorted(DOUBT_POINTS) + [1.0]
    ys = [0.0] + [DOUBT_POINTS[k] for k in sorted(DOUBT_POINTS)] + [1.0]
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if chance <= x1:
            return y0 + (y1 - y0) * (chance - x0) / (x1 - x0)
    return 1.0


# Forwards at home score more than the model predicts: in every season of the replays' out-of-sample
# predictions (2022-23..2026-27 GW17) one predicted 3+ points scored about 0.75 more (0.70 without
# Haaland), against 0.10 away, and no other position has such a gap. FORWARD_HOME_BONUS is fitted on
# all five seasons (0.29-0.47 with one left out), over the level every player's error shares; it fades
# in up to FORWARD_HOME_FULL_POINTS, so fringe forwards aren't lifted. For one-gameweek decisions only
# (the weekly team, the ML manager's armband): in the multi-week planner's transfers the same
# correction gained nothing (-59 points over 19 replay paths).
FORWARD_HOME_BONUS = 0.38
FORWARD_HOME_FULL_POINTS = 3.0


def forward_home_bonus(position: str, points: float, home_share: float) -> float:
    """What to add to a player's predicted points for a one-gameweek decision: FORWARD_HOME_BONUS for a
    forward at home, else 0. `home_share` is the share of his fixtures this gameweek at home (0.5 for
    a double with one of each); `points` already carry his availability, so a player who is out gets 0."""
    if position != "FWD" or not home_share > 0 or not points > 0:
        return 0.0
    return FORWARD_HOME_BONUS * min(home_share, 1.0) * min(points / FORWARD_HOME_FULL_POINTS, 1.0)


def captain_bonus(captain: Candidate, vice: Optional[Candidate]) -> float:
    """Expected extra points from the armband: the captain's points count twice, and when
    he doesn't play the vice-captain's do instead. `points` already include each player's
    chance of playing, so this is E_c + (1 - q_c) * E_v, with q_c = play_probability(p_play)."""
    q = play_probability(captain.p_play)
    return captain.points + (1.0 - q) * (vice.points if vice is not None else 0.0)


def pick_captains(starters: Sequence[Candidate]) -> Tuple[Candidate, Optional[Candidate]]:
    """The (captain, vice) pair with the highest captain_bonus, over every ordered pair
    of starters (110 for an XI).

    A flagged player's cover only tips a close call: at FPL's 75% his points are cut to
    0.91 of normal and he misses 9% of the time (play_probability), so at 6.0 backed by a
    nailed 6.5 he's worth 6.0 + 0.09 * 6.5 = 6.59 against the nailed player's 6.5, while at
    5.4 he loses to a nailed 6.6. Ties go to a vice from another fixture (when the vice can
    matter), then to the usual order: points desc, then id. With every p_play 1.0 the vice
    adds nothing, so this is the top two by points.
    """
    ranked = sorted(starters, key=_rank_key)
    if not ranked:
        raise InfeasibleError("No starters to captain")
    if len(ranked) == 1:
        return ranked[0], None

    def key(pair: Tuple[Candidate, Candidate]):
        c, v = pair
        return (-round(captain_bonus(c, v), 9), c.p_play < 1.0 and same_fixture(c, v),
                _rank_key(c), _rank_key(v))

    return min(((c, v) for c in ranked for v in ranked if v.id != c.id), key=key)


def _check_positions(pool: Sequence[Candidate]) -> None:
    ids = [c.id for c in pool]
    if len(set(ids)) != len(ids):
        raise ValueError("Candidate ids must be unique")
    bad = {c.position for c in pool} - set(POSITIONS)
    if bad:
        raise ValueError(f"Unknown position(s): {sorted(bad)}")


# ------------------------------------------------------------------ best XI (no budget)

def best_xi(pool: Iterable[Candidate]) -> Selection:
    """Highest-scoring valid XI (1 GK, 3-5 DEF, 2-5 MID, 1-3 FWD); no bench.

    Greedy is exact here: the position minimums must be filled, and the remaining
    slots are interchangeable apart from the per-position caps, so taking the best
    remaining players under those caps is optimal.
    """
    pool = list(pool)
    _check_positions(pool)
    by_pos = {p: sorted((c for c in pool if c.position == p), key=_rank_key) for p in POSITIONS}
    for p in POSITIONS:
        if len(by_pos[p]) < XI_MIN[p]:
            raise InfeasibleError(f"Need at least {XI_MIN[p]} {p}, have {len(by_pos[p])}")

    chosen: List[Candidate] = []
    extras: List[Candidate] = []
    for p in POSITIONS:
        chosen.extend(by_pos[p][:XI_MIN[p]])
        extras.extend(by_pos[p][XI_MIN[p]:XI_MAX[p]])
    free = XI_SIZE - len(chosen)
    extras.sort(key=lambda c: (-c.points, POSITIONS.index(c.position), c.id))
    if len(extras) < free:
        raise InfeasibleError(f"Need {XI_SIZE} players, have {len(chosen) + len(extras)}")
    chosen.extend(extras[:free])

    starters = order_starters(chosen)
    captain, vice = pick_captains(starters)
    return Selection(starters=starters, bench=[], captain=captain, vice_captain=vice)


# ------------------------------------------------------------------ best squad (MILP)

def best_squad(pool: Iterable[Candidate], budget: int = DEFAULT_BUDGET,
               max_per_club: int = DEFAULT_MAX_PER_CLUB,
               time_limit: float = 20.0, locked: Iterable[str] = (),
               excluded: Iterable[str] = (), formation: Optional[str] = None) -> Selection:
    """Best 15-man squad within budget/club limits, by expected points: XI + captain
    + bench weighted by BENCH_WEIGHTS / BENCH_GK_WEIGHT.

    The solver counts the best starter's points once more for the captain. pick_captains
    then chooses the armband over the chosen XI, including the vice-captain cover when
    the captain may not play, so its bonus is never below what the solver assumed.

    `locked` ids must be in the squad (they may start or sit on the bench), `excluded` ids
    are dropped from the pool, and `formation` ("4-4-2") fixes the XI's DEF/MID/FWD counts
    (the bench weights stay as above). All three default to nothing.

    Raises InfeasibleError when no valid squad exists (SolveTimeLimit when the solver ran
    out of time first); ValueError for an unknown formation.
    """
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint
    from services.milp_runner import milp                  # one solver thread (HiGHS hangs across threads)
    from scipy.sparse import lil_matrix

    locked_ids, excluded_ids = set(locked), set(excluded)
    xi_counts = parse_formation(formation) if formation else None
    both = sorted(locked_ids & excluded_ids)
    if both:
        raise InfeasibleError(f"{', '.join(both)} can't be both locked and excluded")
    pool = [c for c in pool if c.id not in excluded_ids]
    pool = sorted(pool, key=lambda c: (POSITIONS.index(c.position) if c.position in POSITIONS else 9,
                                       -c.points, c.cost, c.id))
    _check_positions(pool)
    missing = sorted(locked_ids - {c.id for c in pool})
    if missing:
        raise InfeasibleError(f"Locked player(s) not in the pool: {', '.join(missing)}")
    for p in POSITIONS:
        have = sum(c.position == p for c in pool)
        if have < SQUAD_SIZE[p]:
            raise InfeasibleError(f"Need {SQUAD_SIZE[p]} {p}, have {have}")

    n = len(pool)
    points = np.array([c.points for c in pool], dtype=float)
    cost = np.array([c.cost for c in pool], dtype=float)
    clubs = sorted({c.team for c in pool})
    is_gk = np.array([c.position == "GK" for c in pool])

    # Variables, n each: x (in squad), s (starts), k (captain), f (first outfield sub),
    # g (second outfield sub). The other bench players are covered by x - s.
    X, S, K, F, G = (j * n for j in range(5))
    rows: List[Tuple[Dict[int, float], float, float]] = []
    for i in range(n):
        rows.append(({S + i: 1.0, X + i: -1.0}, -np.inf, 0.0))                   # s <= x
        rows.append(({K + i: 1.0, S + i: -1.0}, -np.inf, 0.0))                   # k <= s
        rows.append(({F + i: 1.0, G + i: 1.0, X + i: -1.0, S + i: 1.0}, -np.inf, 0.0))  # f + g <= x - s
    for p in POSITIONS:
        idx = [i for i, c in enumerate(pool) if c.position == p]
        rows.append(({X + i: 1.0 for i in idx}, SQUAD_SIZE[p], SQUAD_SIZE[p]))
        lo, hi = (xi_counts[p], xi_counts[p]) if xi_counts else (XI_MIN[p], XI_MAX[p])
        rows.append(({S + i: 1.0 for i in idx}, lo, hi))
    rows.append(({S + i: 1.0 for i in range(n)}, XI_SIZE, XI_SIZE))
    for var in (K, F, G):
        rows.append(({var + i: 1.0 for i in range(n)}, 1.0, 1.0))
    rows.append(({X + i: float(cost[i]) for i in range(n)}, -np.inf, float(budget)))
    for club in clubs:
        idx = [i for i, c in enumerate(pool) if c.team == club]
        if len(idx) > max_per_club:
            rows.append(({X + i: 1.0 for i in idx}, -np.inf, float(max_per_club)))

    a = lil_matrix((len(rows), 5 * n))
    lb = np.empty(len(rows))
    ub = np.empty(len(rows))
    for r, (coefs, lo, hi) in enumerate(rows):
        for j, v in coefs.items():
            a[r, j] = v
        lb[r], ub[r] = lo, hi

    # Maximise sum(s*p) + sum(k*p) + w_rest*bench + (w1 - w_rest)*f*p + (w2 - w_rest)*g*p
    w1, w2, w_rest = BENCH_WEIGHTS
    w_bench = np.where(is_gk, BENCH_GK_WEIGHT, w_rest)
    gain = np.concatenate([w_bench * points,               # x
                           (1.0 - w_bench) * points,       # s: from bench weight to 1
                           points,                         # captain counts twice
                           (w1 - w_rest) * points,
                           (w2 - w_rest) * points])
    upper = np.ones(5 * n)
    upper[F:F + n][is_gk] = 0                              # subs 1 and 2 are outfielders
    upper[G:G + n][is_gk] = 0
    lower = np.zeros(5 * n)
    for i, c in enumerate(pool):
        if c.id in locked_ids:
            lower[X + i] = 1                               # in the squad (starting or on the bench)
    res = milp(-gain, constraints=LinearConstraint(a.tocsr(), lb, ub),
               integrality=np.ones(5 * n), bounds=Bounds(lower, upper),
               options={"mip_rel_gap": 0.0, "time_limit": time_limit, "presolve": True})
    if res.x is None:
        if res.status == 1:                                # iteration or time limit
            raise SolveTimeLimit(f"No valid squad found in {time_limit:g}s: {res.message}")
        raise InfeasibleError(f"No valid squad: {res.message}")

    x = np.round(res.x[X:X + n]).astype(int)
    s = np.round(res.x[S:S + n]).astype(int)
    starters = order_starters(pool[i] for i in range(n) if s[i])
    bench = order_bench(pool[i] for i in range(n) if x[i] and not s[i])
    captain, vice = pick_captains(starters)
    return Selection(starters=starters, bench=bench, captain=captain, vice_captain=vice,
                     optimal=res.status == 0)


# ------------------------------------------------------------------ validation

def validate_squad(sel: Selection, budget: Optional[int] = DEFAULT_BUDGET,
                   max_per_club: Optional[int] = DEFAULT_MAX_PER_CLUB,
                   full_squad: bool = True) -> List[str]:
    """Constraint violations of a selection (empty list = valid). Used by tests."""
    problems: List[str] = []
    xi = sel.starters
    if len(xi) != XI_SIZE:
        problems.append(f"XI has {len(xi)} players")
    for p in POSITIONS:
        k = sum(c.position == p for c in xi)
        if not XI_MIN[p] <= k <= XI_MAX[p]:
            problems.append(f"XI has {k} {p}")
    squad = list(xi) + list(sel.bench)
    if len({c.id for c in squad}) != len(squad):
        problems.append("Duplicate players")
    if full_squad:
        for p in POSITIONS:
            k = sum(c.position == p for c in squad)
            if k != SQUAD_SIZE[p]:
                problems.append(f"Squad has {k} {p}")
    if budget is not None and sum(c.cost for c in squad) > budget:
        problems.append(f"Over budget: {sum(c.cost for c in squad)} > {budget}")
    if max_per_club is not None:
        for club in {c.team for c in squad}:
            k = sum(c.team == club for c in squad)
            if k > max_per_club:
                problems.append(f"{k} players from {club}")
    if sel.captain not in xi or (sel.vice_captain is not None and sel.vice_captain not in xi):
        problems.append("Captain/vice not in the XI")
    return problems


# ------------------------------------------------------------------ scoring: auto-subs

FORMATION_MIN: Dict[str, int] = {"DEF": 3, "MID": 2, "FWD": 1}


def _counts(players: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    counts = {p: 0 for p in POSITIONS}
    for pl in players:
        counts[pl["position"]] += 1
    return counts


def apply_auto_subs(starters: List[Dict[str, Any]], bench: List[Dict[str, Any]]
                    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Tuple[str, str]]]:
    """FPL automatic substitutions. Each player is a dict with `name`, `position` and
    `played`: True, False (his matches are over and he got no minutes) or None
    (undecided). A starter who didn't play is replaced by the first bench player in
    order (goalkeeper for goalkeeper) who played and keeps 3+ DEF, 2+ MID and 1+ FWD;
    an undecided bench player blocks the ones behind him. Returns (final XI, final bench
    in priority order, [(out, in) names]). A replaced starter takes his replacement's
    bench slot, as the FPL app shows it."""
    xi, slots = list(starters), list(bench)
    subs: List[Tuple[str, str]] = []
    used = set()
    for out in [p for p in starters if p["played"] is False]:
        for i, cand in enumerate(slots):
            if i in used or (cand["position"] == "GK") != (out["position"] == "GK"):
                continue
            counts = _counts(xi)
            counts[out["position"]] -= 1
            counts[cand["position"]] += 1
            if any(counts[p] < n for p, n in FORMATION_MIN.items()):
                continue
            if cand["played"] is None:
                break                      # may still play: no sub until he's decided
            if cand["played"] is False:
                continue
            xi[xi.index(out)] = cand
            slots[i] = out
            used.add(i)
            subs.append((out["name"], cand["name"]))
            break
    return xi, slots, subs
