"""Tests for scripts/analysis/decision_models.py: compact states, the chip chooser, the cached client."""
import json

from scripts.analysis import chip_policy as cp
from scripts.analysis import decision_models as dm
from tests.test_chip_policy import _log, _row


class _Fake:
    """Answers every chip question with `choice` (or raises)."""

    def __init__(self, choice=None, error=None):
        self.choice, self.error, self.asked = choice, error, []

    def ask(self, state, questions):
        self.asked.append((state, questions))
        if self.error:
            raise dm.DecisionModelError(self.error)
        q = next(iter(questions))
        return {"answers": {q: {"type": "choice", "choice": self.choice, "probabilities": {}, "confidence": 0.5}}}


def test_the_chip_state_is_small_and_has_no_names():
    row = _row(12, {"3xc": 6.8, "bboost": 9.1, "freehit": 4.4, "wildcard": 3.0}, **{"bboost": {"later": 12.1, "now0": 9.1}})
    state = dm.chip_state(12, list(cp.CHIPS), row, ("freehit", "bboost", "3xc"))
    assert set(state["chips"]) == {"freehit", "bboost", "3xc"}
    assert state["gameweeks_left_in_window"] == 8 and state["chips_still_to_play_in_window"] == 4
    assert state["chips"]["bboost"]["best_later_visible_gameweek"] == 12.1
    assert "worth_keeping_for_later" not in state["chips"]["bboost"]
    text = json.dumps([state, dm.chip_questions(state)])
    assert len(text) < 3000                      # well inside tev1's ~2,000 tokens
    priced = dm.chip_state(12, list(cp.CHIPS), row, ("freehit", "bboost", "3xc"), priced=True)
    assert priced["chips"]["bboost"]["worth_keeping_for_later"] == 12.1
    assert priced["chips"]["freehit"]["net_if_played_now"] == round(4.4 - 12.0, 1)


def test_the_chooser_leaves_the_wildcard_to_the_rule_and_skips_empty_weeks():
    fake = _Fake("bboost")
    chooser = dm.ChipChooser(fake)
    row = _row(5, {"wildcard": 20.0, "3xc": 1.0})           # wildcard clears the rule's 15
    assert chooser(5, list(cp.CHIPS), row) == "wildcard" and not fake.asked
    row = _row(6, {"wildcard": 1.0, "3xc": 0.0, "bboost": 0.0, "freehit": -1.0})
    assert chooser(6, list(cp.CHIPS), row) is None and not fake.asked      # nothing to gain: no call
    row = _row(7, {"wildcard": 1.0, "3xc": 2.0, "bboost": 5.0, "freehit": 1.0})
    assert chooser(7, list(cp.CHIPS), row) == "bboost"
    state, questions = fake.asked[-1]
    assert set(questions["chip"]["criteria"]) == {"none", "freehit", "bboost", "3xc"}


def test_an_answer_outside_the_options_or_an_error_plays_nothing():
    row = _row(7, {"3xc": 2.0, "bboost": 5.0, "freehit": 1.0})
    assert dm.ChipChooser(_Fake("wildcard"))(7, ["bboost", "3xc"], row) is None
    chooser = dm.ChipChooser(_Fake(error="400: too long"))
    assert chooser(7, ["bboost", "3xc"], row) is None and "error" in chooser.records[0]


def test_simulating_a_season_with_the_chooser():
    lg = _log("a", {10: {"bboost": 15.0}}, base=1.0)
    out = cp.simulate(lg, dm.ChipChooser(_Fake("none")))
    assert all(c == "wildcard" for _, c in out["picks"])          # only the rule's wildcard (forced late) plays


def test_the_client_caches_by_model_state_and_questions(tmp_path, monkeypatch):
    calls = []

    class _Resp:
        status_code = 200
        text = ""

        def json(self):
            return {"answers": {"chip": {"type": "choice", "choice": "none"}}, "usage": {"input_tokens": 10}}

    def post(url, json=None, timeout=None):
        calls.append(json)
        return _Resp()
    monkeypatch.setattr(dm.httpx, "post", post)
    client = dm.SystemOne("tev1:4b", str(tmp_path / "cache.json"))
    assert client.model == "tev1:4b"
    q = {"chip": {"type": "choice", "instructions": "x", "criteria": {"none": "a", "bboost": "b"}}}
    a1 = client.ask({"gameweek": 3}, q)
    a2 = dm.SystemOne("tev1", str(tmp_path / "cache.json")).ask({"gameweek": 3}, q)
    assert a1 == a2 and len(calls) == 1 and calls[0]["model"] == "tev1:4b"
    dm.SystemOne("nimble", str(tmp_path / "cache.json")).ask({"gameweek": 3}, q)
    assert len(calls) == 2


def test_the_menu_decider_plays_the_chosen_option_or_the_recommendation():
    from tests.test_fpl_manager_planner import ALL_CHIPS, MARKET, NOW, SQUAD, current, projections
    proj = projections({**SQUAD, **MARKET, 120: ("MID", "A", 45, 9.0), 141: ("FWD", "B", 45, 9.0)})
    actual = {e: {"points": 2, "minutes": 90} for e in list(SQUAD) + list(MARKET) + [120, 141]}
    chips = {c["chip"]: 19 for c in ALL_CHIPS}

    def run(fake):
        decider = dm.MenuDecider(fake)
        entry = decider(current(), proj, None, 10, chips, state={"chips_used": []}, actual=actual, horizon=4,
                        season="2026-27", deadline=None, now=NOW, time_limit=10)
        return entry, decider.records[0], fake
    entry, rec, fake = run(_Fake("A"))
    assert rec["chosen"] == "plan" and entry["chip"] is None
    state, questions = fake.asked[0]
    assert state["options"]["A"]["chip"] == "none" and "optimiser_recommends" in state["options"]["A"]
    assert len(json.dumps([state, questions])) < 4000
    entry, rec, _ = run(_Fake(error="500"))
    assert rec["chosen"] == rec["recommended"] and rec["error"]
