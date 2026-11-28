"""Tests for scripts/analysis/manager_llm.py: the prompt hides names and clubs, answers are checked."""
import json

import pandas as pd

from scripts.analysis import manager_llm as ml
from services import fpl_manager_planner as planner
from tests.test_fpl_manager_planner import ALL_CHIPS, MARKET, NOW, SQUAD, current, projections


def _options():
    players = {**SQUAD, **MARKET, 120: ("MID", "A", 45, 9.0), 141: ("FWD", "B", 45, 9.0)}
    proj = projections(players)
    for col, prefix in (("name", "Realname "), ("web_name", "Webname "), ("team", "Club")):
        proj[col] = prefix + proj[col].astype(str)
    cur = current()
    for p in cur["squad"]:
        p["name"], p["web_name"], p["team"] = f"Realname {p['element']}", f"Webname {p['element']}", f"Club{p['team']}"
    rec, opts = planner.plan_options(cur, proj, None, 10, ALL_CHIPS, now=NOW, season="2026-27")
    return rec, opts, proj


def _context():
    return {"bank": 5, "free_transfers": 1, "chips": {"wildcard": 19}, "chips_used": [], "recent": []}


def test_prompt_uses_codes_only():
    rec, opts, proj = _options()
    prompt, letters = ml.build_prompt(opts, rec, proj, _context(), ml.Codes("2024-25"))
    assert "Realname" not in prompt and "Webname" not in prompt and "ClubA" not in prompt
    assert letters["A"] == "plan" and set(letters.values()) == set(opts)
    assert "<- the optimiser's recommendation" in prompt


def test_codes_are_stable_and_distinct():
    a, b = ml.Codes("2024-25"), ml.Codes("2024-25")
    assert [a.player(e) for e in (5, 9, 5)] == [b.player(e) for e in (5, 9, 5)]
    assert a.player(5) != a.player(9) and a.club("Arsenal") != a.club("Chelsea")


class _Fake:
    def __init__(self, answer):
        self.answer = answer

    def ask(self, system, prompt):
        self.prompt = prompt
        return {"content": self.answer if isinstance(self.answer, str) else json.dumps(self.answer), "tokens": 10}


def _decide(answer):
    rec, opts, proj = _options()
    decider = ml.LlmDecider(_Fake(answer), "2026-27")
    decider.codes = ml.Codes("2026-27")
    _, letters = ml.build_prompt(opts, rec, proj, _context(), decider.codes)
    state = {"chips_used": []}
    actual = {e: {"points": 2, "minutes": 90} for e in list(SQUAD) + list(MARKET) + [120, 141]}
    entry = decider(current(), proj, None, 10, {c["chip"]: 19 for c in ALL_CHIPS}, state=state, actual=actual,
                    horizon=4, season="2026-27", deadline=None, now=NOW, time_limit=10)
    return entry, decider, opts


def test_the_llm_choice_and_armband_are_applied():
    rec, opts, proj = _options()
    codes = ml.Codes("2026-27")
    _, letters = ml.build_prompt(opts, rec, proj, _context(), codes)
    roll = next(k for k, v in letters.items() if v == "roll")
    xi = [int(p["element"]) for p in opts["roll"].entry["squad"] if p["role"] == "starter"]
    entry, decider, _ = _decide({"option": roll, "captain": codes.player(xi[0]), "vice": codes.player(xi[1]),
                                 "why": "keep it"})
    assert entry["transfers"] == []
    cap = [int(p["element"]) for p in entry["squad"] if p["captain"]]
    vice = [int(p["element"]) for p in entry["squad"] if p["vice_captain"]]
    assert cap == [xi[0]] and vice == [xi[1]]
    rec_ = decider.records[0]
    assert rec_["chosen"] == "roll" and not rec_["fallback"]
    assert set(rec_["options"]) == set(opts)


def test_a_bad_answer_falls_back_to_the_planner():
    entry, decider, opts = _decide("not json at all")
    assert decider.records[0]["chosen"] == decider.records[0]["recommended"]
    assert decider.records[0]["fallback"]
    assert entry["squad"] == opts[decider.records[0]["recommended"]].entry["squad"]


def test_a_bench_captain_is_refused():
    rec, opts, proj = _options()
    codes = ml.Codes("2026-27")
    ml.build_prompt(opts, rec, proj, _context(), codes)
    bench = [int(p["element"]) for p in opts["plan"].entry["squad"] if p["role"] == "bench"]
    entry, decider, _ = _decide({"option": "A", "captain": codes.player(bench[0]), "vice": codes.player(bench[1])})
    assert decider.records[0]["fallback"]
    assert not any(p["captain"] for p in entry["squad"] if p["role"] == "bench")


def _prompt_given(actual):
    rec, opts, proj = _options()
    fake = _Fake({"option": "A"})
    decider = ml.LlmDecider(fake, "2026-27")
    decider(current(), proj, None, 10, {c["chip"]: 19 for c in ALL_CHIPS}, state={"chips_used": []},
            actual=actual, horizon=4, season="2026-27", deadline=None, now=NOW, time_limit=10)
    return fake.prompt


def test_the_outcome_never_reaches_the_prompt():
    # The gameweek's actual points are only used to score the options after the answer
    everyone = list(SQUAD) + list(MARKET) + [120, 141]
    blank = _prompt_given({})
    assert _prompt_given({e: {"points": 2, "minutes": 90} for e in everyone}) == blank
    assert _prompt_given({e: {"points": 20 if e % 2 else 0, "minutes": 90} for e in everyone}) == blank


def test_prices_are_scaled_per_season():
    rec, opts, proj = _options()
    a, _ = ml.build_prompt(opts, rec, proj, _context(), ml.Codes("2024-25"))
    b, _ = ml.build_prompt(opts, rec, proj, _context(), ml.Codes("2023-24"))
    codes = ml.Codes("2024-25")
    assert codes.price_scale != 1.0 and 0.75 <= codes.price_scale <= 1.3
    assert "costs 4.5" not in a and "sells for 8.0" not in a and "Bank 0.5" not in a   # FPL's own numbers
    assert "m:" not in a and "m," not in a                                              # no currency
    assert f"Bank {codes.price(5)}" in a
    assert a != b



# ------------------------------------------------------------------ chip guidance, own start, consultant

def test_chip_guide_lists_each_chip_window():
    rec, opts, proj = _options()
    ctx = dict(_context(), chips={c["chip"]: 19 for c in ALL_CHIPS}, chip_guide=True)
    prompt, _ = ml.build_prompt(opts, rec, proj, ctx, ml.Codes("2024-25"))
    assert "Chip timing" in prompt
    assert prompt.count("gameweek(s) left in its window (to GW19)") == 4
    assert "Rule of thumb: 9+ (7+ in a double)" in prompt
    plain, _ = ml.build_prompt(opts, rec, proj, dict(ctx, chip_guide=False), ml.Codes("2024-25"))
    assert "Chip timing" not in plain


def _start_pool():
    proj = projections({**SQUAD, **MARKET})
    gws = planner.horizon_gameweeks(proj, 10, 4)
    pool = planner.build_pool({"squad": []}, proj, gws, per_position=30, cheap_per_position=4)
    codes = ml.Codes("2024-25")
    return proj, gws, pool, codes, {codes.player(p.element): p for p in pool}


def test_start_prompt_hides_names_and_checks_the_squad():
    proj, gws, pool, codes, by_code = _start_pool()
    prompt = ml.start_prompt(pool, gws, proj, 1000, codes)
    assert "Player " not in prompt and "costs 4.5" not in prompt
    squad = [codes.player(e) for e in SQUAD]
    xi = [codes.player(e) for e, v in SQUAD.items() if v[3] >= 3]
    bench = [codes.player(e) for e in (7, 12, 15)]
    good = {"squad": squad, "xi": xi, "bench": bench, "captain": codes.player(8), "vice": codes.player(9)}
    assert ml.start_problems(by_code, good, 1000, codes) == []
    pick = ml.start_pick(by_code, good, "2024-25", 10, "2024-10-01T10:00:00Z")
    assert [p["role"] for p in pick["players"]].count("starter") == 11
    assert pick["players"][11]["position"] == "GK"                       # spare goalkeeper first on the bench
    assert sum(p["captain"] for p in pick["players"]) == 1
    assert ml.start_problems(by_code, dict(good, captain=codes.player(15)), 1000, codes)    # a substitute
    assert ml.start_problems(by_code, good, 800, codes)                                     # over budget
    assert ml.start_problems(by_code, dict(good, squad=squad[:14]), 1000, codes)
    assert ml.start_problems(by_code, dict(good, xi=["P000"] * 11), 1000, codes)


def _consult(answer):
    rec, opts, proj = _options()
    fake = _Fake(answer)
    decider = ml.ConsultantDecider(fake, "2026-27")
    ml.build_prompt(opts, rec, proj, _context(), decider.codes)          # assign codes as the prompt will
    actual = {e: {"points": 2, "minutes": 90} for e in list(SQUAD) + list(MARKET) + [120, 141]}
    entry = decider(current(), proj, None, 10, {c["chip"]: 19 for c in ALL_CHIPS}, state={"chips_used": []},
                    actual=actual, horizon=4, season="2026-27", deadline=None, now=NOW, time_limit=10)
    return entry, decider, fake


def test_the_consultant_approves_or_re_plans():
    entry, decider, fake = _consult({"approve": True})
    rec = decider.records[0]
    assert rec["chosen"] == rec["recommended"] and not rec["fallback"]
    assert "Realname" not in fake.prompt and "Other players you could ask for" in fake.prompt
    codes = decider.codes
    entry, decider, _ = _consult({"approve": False, "keep": [codes.player(12)], "sell": [codes.player(15)]})
    rec = decider.records[0]
    assert rec["chosen"] == "consult" and "consult" in rec["options"]
    elements = {p["element"] for p in entry["squad"]}
    assert 12 in elements and 15 not in elements


def test_the_consultant_falls_back_when_orders_cant_be_met():
    entry, decider, _ = _consult({"approve": False, "chip": "triple captain"})
    assert entry["chip"] == "3xc"
    codes = decider.codes
    entry, decider, _ = _consult({"approve": False, "keep": [codes.player(12)], "sell": [codes.player(12)]})
    rec = decider.records[0]
    assert rec["chosen"] == rec["recommended"] and rec["fallback"]


def test_the_consultant_prompt_ignores_the_outcome():
    prompts = []
    for pts in (0, 2, 20):
        rec, opts, proj = _options()
        fake = _Fake({"approve": True})
        decider = ml.ConsultantDecider(fake, "2026-27")
        actual = {e: {"points": pts, "minutes": 90} for e in list(SQUAD) + list(MARKET) + [120, 141]}
        decider(current(), proj, None, 10, {c["chip"]: 19 for c in ALL_CHIPS}, state={"chips_used": []},
                actual=actual, horizon=4, season="2026-27", deadline=None, now=NOW, time_limit=10)
        prompts.append(fake.prompt)
    assert prompts[0] == prompts[1] == prompts[2]


# ------------------------------------------------------------------ chip patience (prices each chip)

def _chip_context(end=19, **kw):
    return dict(_context(), chips={c["chip"]: end for c in ALL_CHIPS}, **kw)


def test_patience_prices_each_chip():
    rec, opts, proj = _options()
    values = ml.chip_values(opts, _chip_context())
    assert set(values) == {"wildcard", "freehit", "bboost", "3xc"}
    for v in values.values():
        assert v["net"] == round(v["gain"] - v["keep"], 2) and not v["forced"]
    assert values["wildcard"]["keep"] == planner.WILDCARD_MIN_GAIN
    assert values["freehit"]["keep"] == planner.FREE_HIT_MIN_GAIN
    prompt, _ = ml.build_prompt(opts, rec, proj, _chip_context(chip_guide=True, patience=True), ml.Codes("2024-25"))
    assert "Chip value" in prompt and "Chip timing" not in prompt and "Rule of thumb" not in prompt
    assert prompt.count("kept; net ") == 4
    assert prompt.count("net after its value kept") == sum(1 for k in opts if k in values)
    old, _ = ml.build_prompt(opts, rec, proj, _chip_context(chip_guide=True), ml.Codes("2024-25"))
    assert "Chip timing" in old and "Chip value" not in old and "net after" not in old


def test_a_closing_window_makes_keeping_worth_nothing():
    rec, opts, proj = _options()
    values = ml.chip_values(opts, _chip_context(end=10))
    assert all(v["forced"] and v["keep"] == 0 and v["net"] == v["gain"] for v in values.values())


def test_the_patient_system_prompt_only_adds_the_chip_rule():
    assert ml.CONSULT_SYSTEM_PATIENT.replace(ml.PATIENCE_RULE + "\n", "") == ml.CONSULT_SYSTEM
    assert ml.CONSULT_SYSTEM_PATIENT.endswith(ml.CONSULT_SYSTEM.splitlines()[-1])


def _consult_with(answer, **kw):
    rec, opts, proj = _options()
    fake = _Fake(answer)
    decider = ml.ConsultantDecider(fake, "2026-27", chip_guide=True, **kw)
    ml.build_prompt(opts, rec, proj, _context(), decider.codes)
    actual = {e: {"points": 2, "minutes": 90} for e in list(SQUAD) + list(MARKET) + [120, 141]}
    entry = decider(current(), proj, None, 10, {c["chip"]: 19 for c in ALL_CHIPS}, state={"chips_used": []},
                    actual=actual, horizon=4, season="2026-27", deadline=None, now=NOW, time_limit=10)
    return entry, decider, fake


def test_the_guard_drops_a_chip_ordered_at_a_negative_net():
    entry, decider, _ = _consult_with({"approve": False, "chip": "wildcard"}, patience=True, chip_guard=True)
    rec = decider.records[0]
    assert rec["chip_values"]["wildcard"]["net"] < 0
    assert entry["chip"] == "3xc" and any("dropped by the guard" in n for n in rec["fallback"])
    entry, decider, _ = _consult_with({"approve": False, "chip": "wildcard"}, patience=True)   # no guard
    assert entry["chip"] == "wildcard"
    entry, decider, _ = _consult_with({"approve": False, "chip": "none"}, patience=True, chip_guard=True)
    assert entry["chip"] is None                                     # holding a recommended chip stays allowed


def test_a_probe_asks_the_patient_prompt_on_the_same_state():
    try:
        _consult_with({"approve": True}, probe_gws=[10])
        raise AssertionError("the probe should stop the path")
    except ml.ProbeDone:
        pass
    rec, opts, proj = _options()
    fake = _Fake({"approve": True})
    decider = ml.ConsultantDecider(fake, "2026-27", chip_guide=True, probe_gws=[10])
    seen = []
    fake.ask = lambda system, prompt: seen.append((system, prompt)) or {"content": '{"approve": true}', "tokens": 1}
    actual = {e: {"points": 2, "minutes": 90} for e in list(SQUAD) + list(MARKET) + [120, 141]}
    try:
        decider(current(), proj, None, 10, {c["chip"]: 19 for c in ALL_CHIPS}, state={"chips_used": []},
                actual=actual, horizon=4, season="2026-27", deadline=None, now=NOW, time_limit=10)
    except ml.ProbeDone:
        pass
    (s1, p1), (s2, p2) = seen
    assert s1 == ml.CONSULT_SYSTEM and "Chip timing" in p1
    assert s2 == ml.CONSULT_SYSTEM_PATIENT and "Chip value" in p2
    assert decider.records[0]["probe"]["approve"] is True


def test_a_net_just_below_zero_never_shows_as_zero():
    assert ml.shown_net(-0.03) == "-0.1" and ml.shown_net(-0.01) == "-0.1"
    assert ml.shown_net(0.0) == "+0.0" and ml.shown_net(0.04) == "+0.0" and ml.shown_net(1.04) == "+1.0"
    assert ml.shown_net(-3.36) == "-3.4" and ml.shown_net(0.2) == "+0.2"


# ------------------------------------------------------------------ chips from the DP model, the LLM on the rest

class _StubDP:
    managed = planner.CHIPS

    def __init__(self, choice):
        self.choice = choice

    def choose(self, gw, held, gains, visible=None):
        return self.choice

    def keep_value(self, gw, held, chip):
        return 5.0


def test_with_the_chip_model_the_llm_reviews_a_fixed_chip():
    rec, opts, proj = _options()
    fake = _Fake({"approve": False, "chip": "wildcard"})
    decider = ml.ConsultantDecider(fake, "2026-27", chip_guide=True, patience=True, dp=_StubDP("bboost"))
    actual = {e: {"points": 2, "minutes": 90} for e in list(SQUAD) + list(MARKET) + [120, 141]}
    entry = decider(current(), proj, None, 10, {c["chip"]: 19 for c in ALL_CHIPS}, state={"chips_used": []},
                    actual=actual, horizon=4, season="2026-27", deadline=None, now=NOW, time_limit=10)
    r = decider.records[0]
    assert entry["chip"] == "bboost" and r["recommended"] == "bboost" and r["dp"]["choice"] == "bboost"
    assert any("ignored" in n for n in r["fallback"])
    assert "Chip this gameweek: Bench boost" in fake.prompt and "Chip value" not in fake.prompt
    assert "Wildcard now" not in fake.prompt                       # other chips' options aren't offered
    assert "Chips are decided" not in ml.CONSULT_SYSTEM_DP and "fixed by a chip-timing model" in ml.CONSULT_SYSTEM_DP
    assert ml.CAPTAIN_RULE in ml.CONSULT_SYSTEM_DP


def test_the_chip_model_can_hold_every_chip():
    rec, opts, proj = _options()
    fake = _Fake({"approve": True})
    decider = ml.ConsultantDecider(fake, "2026-27", dp=_StubDP(None))
    actual = {e: {"points": 2, "minutes": 90} for e in list(SQUAD) + list(MARKET) + [120, 141]}
    entry = decider(current(), proj, None, 10, {c["chip"]: 19 for c in ALL_CHIPS}, state={"chips_used": []},
                    actual=actual, horizon=4, season="2026-27", deadline=None, now=NOW, time_limit=10)
    assert entry["chip"] is None and decider.records[0]["dp"]["rule"] == "3xc"
    assert "Chip this gameweek: none" in fake.prompt
