"""Tests for scripts/analysis/manager_llm_scopes.py: the LLM is a stub, the pool is synthetic."""
import json
import re
from datetime import datetime, timezone

import pandas as pd
import pytest

from scripts.analysis import manager_llm_scopes as ms
from services import fpl_manager as fm
from services import team_optimizer as opt

GWS = [10, 11, 12, 13]
NOW = datetime(2026, 11, 2, 12, 0, tzinfo=timezone.utc)
CHIPS = {c: 19 for c in ("wildcard", "freehit", "bboost", "3xc")}

# element: (position, club, price, points per gameweek); the first 15 are owned
SQUAD = {
    1: ("GK", "Arsenal", 45, 4.0), 2: ("GK", "Brentford", 40, 1.0),
    3: ("DEF", "Arsenal", 50, 4.0), 4: ("DEF", "Brentford", 50, 4.0), 5: ("DEF", "Chelsea", 45, 3.5),
    6: ("DEF", "Everton", 45, 3.0), 7: ("DEF", "Fulham", 40, 1.0),
    8: ("MID", "Chelsea", 80, 6.0), 9: ("MID", "Everton", 70, 5.0), 10: ("MID", "Fulham", 65, 4.5),
    11: ("MID", "Leeds", 60, 4.0), 12: ("MID", "Wolves", 45, 1.0),
    13: ("FWD", "Leeds", 75, 5.0), 14: ("FWD", "Wolves", 65, 4.5), 15: ("FWD", "Spurs", 45, 1.0),
}
MARKET = {
    101: ("GK", "Chelsea", 45, 0.5), 102: ("GK", "Spurs", 40, 0.5),
    103: ("DEF", "Leeds", 45, 0.5), 104: ("DEF", "Wolves", 40, 0.5), 105: ("DEF", "Spurs", 45, 0.5),
    106: ("MID", "Arsenal", 45, 0.5), 107: ("MID", "Brentford", 45, 0.5), 108: ("MID", "Spurs", 45, 0.5),
    109: ("FWD", "Arsenal", 45, 0.5), 110: ("FWD", "Brentford", 45, 0.5), 111: ("FWD", "Chelsea", 45, 0.5),
}
UPGRADE = {**MARKET, 108: ("MID", "Spurs", 45, 4.5)}     # the planner would buy 108 for 12


def projections(players):
    rows = []
    for e, (pos, club, price, pts) in players.items():
        for gw in GWS:
            rows.append({"element": e, "name": f"Realname {e}", "web_name": f"Web{e}", "position": pos, "team": club,
                         "now_cost": price, "gameweek": gw, "fixtures": 1, "opponents": "Ipswich",
                         "predicted_points": pts, "availability": 1.0, "status": "a"})
    return pd.DataFrame(rows)


def state_and_current(squad=SQUAD, bank=0, free_transfers=1):
    players = [{"element": e, "name": f"Realname {e}", "web_name": f"Web{e}", "position": pos, "team": club,
                "purchase_price": price, "now_cost": price, "selling_price": price, "role": "starter"}
               for e, (pos, club, price, _) in squad.items()]
    state = {"season": "2026-27", "gameweek": GWS[0] - 1, "squad": players, "bank": bank,
             "free_transfers": free_transfers, "chips_used": [], "history": []}
    current = {"squad": players, "bank": bank, "free_transfers": free_transfers}
    return state, current


class Stub:
    """Answers in order; each answer is a dict or a function of the prompt. Records the prompts."""
    calls = tokens = 0

    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def ask(self, system, prompt):
        self.prompts.append(prompt)
        a = self.answers.pop(0)
        a = a(prompt) if callable(a) else a
        return {"content": json.dumps(a), "tokens": 100}


def decide(decider, players=None, chips=None, actual=None):
    state, current = state_and_current()
    return decider(current, projections(players or {**SQUAD, **MARKET}), fm.DEFAULT_RULES.to_dict(), GWS[0],
                   chips or {}, state=state, actual=actual or {}, horizon=4, season="2026-27",
                   deadline="2026-11-07T11:00:00Z", now=NOW, time_limit=10.0), state


def code_of(decider, element):
    return decider.codes.player(element)


def xi_of(entry):
    return {p["element"] for p in entry["squad"] if p["role"] == "starter"}


def captain_of(entry):
    return next(p["element"] for p in entry["squad"] if p["captain"])


# ------------------------------------------------------------------ pure helpers

def test_codes_are_stable_per_season_and_reversible():
    a, b, c = ms.Codes("2024-25"), ms.Codes("2024-25"), ms.Codes("2023-24")
    assert [a.player(e) for e in (5, 9, 5)] == [b.player(e) for e in (5, 9, 5)]
    assert a.player(5) == a.player(5) and a.player(5) != a.player(9)
    assert re.fullmatch(r"P\d{3}", a.player(5)) and a.element(a.player(5)) == 5 and a.element(" p" + a.player(5)[1:]) == 5
    assert a.element("P000") is None and a.element(None) is None
    assert a.club("Arsenal") == b.club("Arsenal") and re.fullmatch(r"Club [A-Z]", a.club("Arsenal"))
    assert [c.player(e) for e in (5, 9)] != [a.player(e) for e in (5, 9)]


def test_chip_names_and_answers_are_read_leniently():
    assert [ms.chip_key(x) for x in ("Bench boost", "TC", "wildcard", "Free hit", None, "none", "")] == \
        ["bboost", "3xc", "wildcard", "freehit", None, None, None]
    assert ms.parse_answer('{"a": 1}') == {"a": 1}
    assert ms.parse_answer('Sure: {"a": 1} done') == {"a": 1}
    assert ms.parse_answer("nothing") == {} and ms.parse_answer("[1]") == {}


def test_lineup_problems_and_relineup():
    pool = [type("P", (), {"element": e, "position": pos})() for e, (pos, *_rest) in SQUAD.items()]
    xi = [1, 3, 4, 5, 6, 8, 9, 10, 11, 13, 14]
    assert ms.lineup_problems(pool, xi, [7, 12, 15]) == []
    assert ms.lineup_problems(pool, xi, [7, 12]) != []                       # a substitute missing
    assert any("GK" in p for p in ms.lineup_problems(pool, [2] + xi[1:-1] + [1], [7, 12, 14]))  # two GK
    assert ms.lineup_problems(pool, xi[:-1] + [999], [7, 12, 15]) == ["a player named isn't in the squad"]
    entry = {"squad": [{"element": e, "position": pos, "role": "starter" if e in xi else "bench",
                        "bench_order": None, "captain": e == 8, "vice_captain": e == 9}
                       for e, (pos, *_rest) in SQUAD.items()]}
    out = ms.relineup(entry, [e if e != 14 else 15 for e in xi], [14, 12, 7], 13, 8)
    assert xi_of(out) == set(xi) - {14} | {15} and captain_of(out) == 13
    bench = sorted((p for p in out["squad"] if p["role"] == "bench"), key=lambda p: p["bench_order"])
    assert [(p["element"], p["bench_order"]) for p in bench] == [(2, 1), (14, 2), (12, 3), (7, 4)]
    assert captain_of(entry) == 8                                            # the input is unchanged


# ------------------------------------------------------------------ the decider

def test_inplace_scores_the_llm_team_against_the_planner_and_plays_the_planner():
    actual = {e: {"points": 2, "minutes": 90} for e in SQUAD}
    actual[9] = {"points": 15, "minutes": 90}                 # the planner's vice hauls
    actual[15] = {"points": 8, "minutes": 90}                 # a substitute who would have started

    def armband(prompt):
        return {"captain": d.codes.player(9), "vice": d.codes.player(8)}

    def team(prompt):
        xi = re.search(r"suggests XI ([P\d ]+), bench", prompt).group(1).split()
        out = [c for c in xi if c != d.codes.player(14)] + [d.codes.player(15)]
        return {"xi": out, "bench": [d.codes.player(14), d.codes.player(12), d.codes.player(7)],
                "captain": d.codes.player(9), "vice": d.codes.player(8)}

    d = ms.Decider(Stub(armband, team), "2026-27", inplace=True)
    entry, _ = decide(d, actual=actual)
    assert captain_of(entry) == 8 and 14 in xi_of(entry)      # the planner's entry is what's played
    rec = d.records[0]
    base = 9 * 2 + 15 + 2 + 2                                 # XI with captain 8 (2 x 2)
    assert rec["points"]["planner"] == base
    assert rec["points"]["armband"] == base - 2 + 15          # captain 9 instead of 8
    assert rec["points"]["team"] == base - 2 + 15 - 2 + 8     # ... and 15 for 14
    assert rec["points"]["lineup"] == base - 2 + 8            # the optimiser's armband for the LLM's XI
    assert rec["changed"] == {"captain": True, "xi": True, "bench": True, "team_captain": True}


def test_an_invalid_answer_is_repaired_once_then_falls_back():
    d = ms.Decider(Stub({"captain": "P000", "vice": "P001"}, lambda p: {"captain": d.codes.player(9),
                                                                         "vice": d.codes.player(8)}),
                   "2026-27", ("armband",))
    entry, _ = decide(d)
    assert captain_of(entry) == 9 and d.records[0]["team"]["problems"][0].startswith("repaired")
    assert "It is invalid" in d.llm.prompts[1]
    d = ms.Decider(Stub({"captain": "P000"}, {"captain": "P000"}), "2026-27", ("armband",))
    entry, _ = decide(d)
    assert captain_of(entry) == 8 and d.records[0]["team"]["fallback"] is True


def test_llm_transfers_become_a_valid_entry():
    d = ms.Decider(Stub(lambda p: {"transfers": [{"out": d.codes.player(12), "in": d.codes.player(108)}],
                                   "why": "upgrade"}), "2026-27", ("transfers",))
    entry, state = decide(d, players={**SQUAD, **UPGRADE})
    assert [(t["out"]["element"], t["in"]["element"]) for t in entry["transfers"]] == [(12, 108)]
    assert fm.validate_entry(state, entry) == [] and entry["hits"] == 0 and entry["chip"] is None
    assert 108 in xi_of(entry)                                 # the optimiser picks the XI


def test_transfers_the_rules_forbid_are_sent_back():
    # Two moves with one free transfer is a hit (allowed); a fourth Spurs player isn't
    spurs = {**SQUAD, **UPGRADE, 112: ("FWD", "Spurs", 45, 4.0), 113: ("DEF", "Spurs", 40, 3.0)}

    def too_many(prompt):
        return {"transfers": [{"out": d.codes.player(12), "in": d.codes.player(108)},
                              {"out": d.codes.player(14), "in": d.codes.player(112)},
                              {"out": d.codes.player(7), "in": d.codes.player(113)}]}

    d = ms.Decider(Stub(too_many, lambda p: {"transfers": []}), "2026-27", ("transfers",))
    entry, _ = decide(d, players=spurs)
    assert entry["transfers"] == []
    problems = d.records[0]["squad"]["problems"]
    assert problems[0].startswith("repaired") and "Spurs" in problems[0]


def test_chips_and_the_wildcard_squad():
    def wildcard(prompt):
        keep = [e for e in SQUAD if e not in (12, 7)]
        return {"chip": "Wildcard", "squad": [d.codes.player(e) for e in keep + [108, 104]]}

    d = ms.Decider(Stub(wildcard), "2026-27", ("chips", "transfers", "squad"))
    entry, state = decide(d, chips=CHIPS)
    assert entry["chip"] == "wildcard" and entry["hits"] == 0 and len(entry["transfers"]) == 2
    assert fm.validate_entry(state, entry) == []
    # chips only: the optimiser builds the chip's plan
    d = ms.Decider(Stub({"chip": "bench boost"}), "2026-27", ("chips",))
    entry, _ = decide(d, chips=CHIPS)
    assert entry["chip"] == "bboost"
    # a chip that isn't available is sent back, then the rules' choice is played
    d = ms.Decider(Stub({"chip": "Triple captain"}, {"chip": "Triple captain"}), "2026-27", ("chips",))
    entry, _ = decide(d, chips={"bboost": 19})
    assert entry["chip"] is None and d.records[0]["squad"]["fallback"] is True


def test_prompts_never_show_real_names_or_clubs():
    answers = [lambda p: {"chip": "none", "transfers": []},
               lambda p: {"xi": re.search(r"suggests XI ([P\d ]+), bench", p).group(1).split(),
                          "bench": re.search(r"bench in order ([P\d ]+)\.", p).group(1).split()[1:],
                          "captain": re.search(r"captain (P\d+)", p).group(1),
                          "vice": re.search(r"vice (P\d+)", p).group(1)}]
    d = ms.Decider(Stub(*answers), "2026-27", ms.VARIANTS["llm_all"])
    decide(d, chips=CHIPS)
    assert len(d.llm.prompts) == 2
    for prompt in d.llm.prompts:
        for word in ("Realname", "Web", "Arsenal", "Spurs", "Chelsea", "Ipswich", "Wolves"):
            assert word not in prompt
    assert "Players you can buy:" in d.llm.prompts[0] and "Bench boost now" in d.llm.prompts[0]


def test_scopes_are_checked():
    with pytest.raises(ValueError):
        ms.Decider(Stub(), "2026-27", ("plans", "chips"))
    with pytest.raises(ValueError):
        ms.Decider(Stub(), "2026-27", ("everything",))


def test_report_tables():
    rec = {"points": {"planner": 50, "armband": 54, "lineup": 49, "team": 53},
           "changed": {"captain": True, "xi": False, "bench": True, "team_captain": True}}
    path = {"label": "llm_chips", "season": "2024-25", "start_gw": 1, "llm_model": "m", "effort": "medium",
            "decisions": [], "tokens": 10,
            "llm": {"total": 110, "gameweeks": [{"gameweek": 1, "points": 60, "chip": "bboost", "hits": 0},
                                                {"gameweek": 2, "points": 50, "chip": None, "hits": 1}]},
            "default": {"total": 100, "gameweeks": [{"gameweek": 1, "points": 50, "chip": None, "hits": 0},
                                                    {"gameweek": 2, "points": 50, "chip": None, "hits": 0}]}}
    text = ms.report([{"label": "inplace", "llm_model": "m", "effort": "medium", "decisions": [rec, rec],
                       "tokens": 5}, path])
    assert "| Armband (planner's XI) | 2 | +8 | +4.00" in text
    assert "| llm_chips | 2024-25 | 1-2 | 110 | 100 | +5.00" in text and "Bench boost 1" in text and "| 1/0 |" in text


def test_owned_players_keep_the_games_price_when_the_projections_differ():
    # The projections price player 13 at 8.0m, the game at 7.5m (as the replay's prices file can):
    # an LLM entry must use the game's price, or the replay rejects it and rolls the team over
    players = {**SQUAD, **UPGRADE}
    proj = projections(players)
    proj.loc[proj["element"] == 13, "now_cost"] = 80
    d = ms.Decider(Stub(lambda p: {"transfers": [{"out": d.codes.player(12), "in": d.codes.player(108)}]}),
                   "2026-27", ("transfers",))
    state, current = state_and_current()
    entry = d(current, proj, fm.DEFAULT_RULES.to_dict(), GWS[0], {}, state=state, actual={}, horizon=4,
              season="2026-27", deadline="2026-11-07T11:00:00Z", now=NOW, time_limit=10.0)
    game_prices = {e: price for e, (_, _, price, _) in players.items()}
    assert fm.validate_entry(state, entry, fm.DEFAULT_RULES, game_prices) == []
    assert next(p for p in entry["squad"] if p["element"] == 13)["now_cost"] == 75


def test_a_failed_answer_keeps_the_llms_chip_choice():
    # "No chip" with impossible transfers, twice: the optimiser's plan without a chip, not the rules' chip
    bad = {"chip": "none", "transfers": [{"out": "P000", "in": "P001"}]}
    d = ms.Decider(Stub(bad, bad), "2026-27", ("chips", "transfers"))
    players = {**SQUAD, **MARKET}
    for e in (2, 7, 12, 15):                       # a strong bench: the rules would play bench boost
        pos, club, price, _ = players[e]
        players[e] = (pos, club, price, 3.5)
    entry, _ = decide(d, players=players, chips=CHIPS)
    assert d.records[0]["recommended"] == "bboost"
    assert entry["chip"] is None and d.records[0]["squad"]["fallback"] is True


# ------------------------------------------------------------------ leakage

def _prompts_given(actual, scopes):
    """Every prompt one gameweek's decision sends, with `actual` as the gameweek's points."""
    def answer(prompt):
        if '"xi"' in prompt:
            return {"xi": re.search(r"suggests XI ([P\d ]+), bench", prompt).group(1).split(),
                    "bench": re.search(r"bench in order ([P\d ]+)\.", prompt).group(1).split()[1:],
                    "captain": re.search(r"captain (P\d+)", prompt).group(1),
                    "vice": re.search(r"vice (P\d+)", prompt).group(1)}
        if '"captain"' in prompt:
            return {"captain": re.search(r"captain (P\d+)", prompt).group(1),
                    "vice": re.search(r"vice (P\d+)", prompt).group(1)}
        return {"chip": "none", "transfers": []}

    stub = Stub(*([answer] * 4))
    d = ms.Decider(stub, "2026-27", scopes, inplace=not scopes)
    decide(d, players={**SQUAD, **UPGRADE}, chips=CHIPS, actual=actual)
    return stub.prompts


@pytest.mark.parametrize("scopes", [(), ms.VARIANTS["llm_all"]])
def test_the_outcome_never_reaches_the_prompt(scopes):
    # The gameweek's actual points only score the choices after the answers
    everyone = list(SQUAD) + list(UPGRADE)
    blank = _prompts_given({}, scopes)
    assert len(blank) >= 2
    assert _prompts_given({e: {"points": 2, "minutes": 90} for e in everyone}, scopes) == blank
    assert _prompts_given({e: {"points": 20 if e % 2 else 0, "minutes": 90} for e in everyone}, scopes) == blank


def test_prices_are_scaled_per_season_and_have_no_currency():
    a, b = ms.Codes("2024-25"), ms.Codes("2023-24")
    assert 0.75 <= a.price_scale <= 1.3 and a.price_scale != b.price_scale
    d = ms.Decider(Stub({"transfers": []}), "2026-27", ("transfers",))
    decide(d, players={**SQUAD, **UPGRADE})
    prompt = d.llm.prompts[0]
    assert "costs 4.5" not in prompt and "sells for 8.0" not in prompt                   # FPL's own numbers
    assert not re.search(r"\d m\b|\dm\b", prompt)                                         # no currency
    assert f"costs {d.codes.price(45)}" in prompt and f"Bank {d.codes.price(0)}" in prompt
