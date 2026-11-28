"""Tests for scripts/analysis/chip_policy.py: the chip-timing decision model and its evaluation on logs."""
from scripts.analysis import chip_policy as cp


def _row(gw, gains, real=None, **extra):
    chips = {}
    for c in cp.CHIPS:
        g = gains.get(c, 0.0)
        chips[c] = {"gain": g, "rule_gain": g, "now0": g, "later": 0.0, "double": False,
                    "end": 19 if gw <= 19 else 38, "within": False,
                    "real_now": (real or {}).get(c, int(g)), "real_h": (real or {}).get(c, int(g))}
        chips[c].update(extra.get(c, {}))
    return {"gameweek": gw, "chips": chips}


def _log(season, spikes, base=1.0):
    """A season where every chip gains `base` each week except the spikes {gw: {chip: gain}}."""
    rows = []
    for gw in range(2, 39):
        gains = {c: base for c in cp.CHIPS}
        gains.update(spikes.get(gw, {}))
        rows.append(_row(gw, gains))
    return {"season": season, "rows": rows, "chips_played": []}


def test_the_values_fall_as_the_window_closes_and_the_policy_waits_for_the_spike():
    logs = [_log(s, {15: {"3xc": 20.0}}) for s in ("a", "b", "c")]
    dp = cp.DPPolicy(logs, smooth=0)
    assert dp.keep_value(5, cp.CHIPS, "3xc") > dp.keep_value(16, cp.CHIPS, "3xc")
    assert dp.keep_value(19, cp.CHIPS, "3xc") == 0                    # the window ends: keeping is worth nothing
    assert dp.choose(5, cp.CHIPS, {"3xc": 5.0}) is None               # 5 now < the 20 it expects at GW15
    assert dp.choose(15, cp.CHIPS, {"3xc": 20.0}) == "3xc"
    assert dp.choose(19, ["3xc"], {"3xc": 1.0}) == "3xc"              # last chance: anything positive


def test_a_chip_with_nothing_to_gain_is_never_played():
    dp = cp.DPPolicy([_log("a", {})], smooth=0)
    assert dp.choose(19, cp.CHIPS, {c: 0.0 for c in cp.CHIPS}) is None
    assert dp.choose(19, cp.CHIPS, {c: -2.0 for c in cp.CHIPS}) is None


def test_the_free_hit_and_wildcard_cant_be_played_in_gw1():
    assert not cp.planner_window_open("wildcard", 1) and not cp.planner_window_open("freehit", 1)
    assert cp.planner_window_open("3xc", 1) and cp.planner_window_open("wildcard", 2)


def test_visible_look_ahead_waits_for_a_better_week_already_in_sight():
    logs = [_log(s, {}) for s in ("a", "b")]
    dp = cp.DPPolicy(logs, smooth=0)
    gains = {"3xc": 30.0}
    assert dp.choose(5, cp.CHIPS, gains) == "3xc"
    assert dp.choose(5, cp.CHIPS, gains, visible={"3xc": {"now0": 8.0, "later": 12.0}}) is None


def test_the_oracle_picks_the_best_weeks_one_chip_each():
    lg = _log("a", {4: {"3xc": 9.0, "bboost": 8.0}, 6: {"bboost": 7.0}, 25: {"freehit": 15.0}}, base=0.0)
    orc = cp.oracle(lg)
    picks = dict((c, gw) for gw, c in orc["picks"])
    assert picks["3xc"] == 4 and picks["bboost"] == 6 and picks["freehit"] == 25
    assert orc["real_h"] == 9 + 7 + 15
    assert len({gw for gw, _ in orc["picks"]}) == len(orc["picks"])     # one chip a gameweek


def test_simulate_resets_the_chips_each_half_and_sums_realized_gains():
    lg = _log("a", {}, base=0.0)
    seen = []

    def choose(gw, held, row):
        seen.append((gw, tuple(held)))
        return "wildcard" if gw in (3, 21) else None
    out = cp.simulate(lg, choose)
    assert out["picks"] == [(3, "wildcard"), (21, "wildcard")]
    assert dict(seen)[20] == tuple(sorted(cp.CHIPS))


def test_rule_choice_follows_the_planner_thresholds():
    row = _row(5, {"3xc": 9.5, "bboost": 5.0, "freehit": 3.0, "wildcard": 4.0})
    assert cp.rule_choice(5, cp.CHIPS, row["chips"]) == "3xc"
    row = _row(5, {"3xc": 6.0, "bboost": 5.0, "freehit": 3.0, "wildcard": 4.0})
    assert cp.rule_choice(5, cp.CHIPS, row["chips"]) is None
    row = _row(18, {"3xc": 6.0, "bboost": 5.0, "freehit": 3.0, "wildcard": 4.0})   # 2 weeks left, 4 chips: crowded
    assert cp.rule_choice(18, cp.CHIPS, row["chips"]) == "3xc"


def test_a_model_for_some_chips_leaves_the_others_alone():
    logs = [_log(s, {15: {"3xc": 20.0, "wildcard": 40.0}}) for s in ("a", "b")]
    dp = cp.DPPolicy(logs, smooth=0, chips=["3xc", "bboost", "freehit"])
    assert dp.managed == ("freehit", "bboost", "3xc")
    assert dp.keep_value(5, cp.CHIPS, "wildcard") == 0
    assert dp.choose(15, cp.CHIPS, {"wildcard": 40.0, "3xc": 20.0}) == "3xc"     # never the wildcard
    assert dp.choose(5, ["wildcard"], {"wildcard": 40.0}) is None



def test_relative_training_puts_every_season_on_one_level():
    plain = cp.DPPolicy([_log("a", {15: {"3xc": 20.0}}), _log("b", {15: {"3xc": 20.0}})], smooth=0)
    # the same season once more with every gain halved: on its own level it's the same season
    halved = _log("c", {15: {"3xc": 10.0}}, base=0.5)
    rel = cp.DPPolicy([_log("a", {15: {"3xc": 20.0}}), halved], smooth=0, relative=True)
    raw = cp.DPPolicy([_log("a", {15: {"3xc": 20.0}}), halved], smooth=0)
    # rescaled to the average level, the two seasons become the same season
    spikes = [g["3xc"] for g in rel.by_gw[15]]
    assert abs(spikes[0] - spikes[1]) < 1e-9
    assert abs(rel.keep_value(5, cp.CHIPS, "3xc") - 0.75 * plain.keep_value(5, cp.CHIPS, "3xc")) < 1e-6
    assert [g["3xc"] for g in raw.by_gw[15]] == [20.0, 10.0]          # without it they disagree
    assert rel.levels["c"] < rel.levels["a"]


def test_season_level_follows_the_season_slowly_and_stays_in_bounds():
    dp = cp.DPPolicy([_log("a", {}), _log("b", {})], smooth=0, relative=True)
    level = cp.SeasonLevel(dp)
    assert level.factor() == 1.0                                   # nothing seen yet: assume a normal season
    level.update(2, {c: 0.5 for c in dp.managed})                  # half the usual gains
    first = level.factor()
    assert 0.9 < first < 1.0                                       # one week moves it a little
    for gw in range(3, 30):
        level.update(gw, {c: 0.5 for c in dp.managed})
    assert 0.5 <= level.factor() < 0.6                             # many weeks: close to the season's level
    low = cp.SeasonLevel(dp)
    for gw in range(2, 38):
        low.update(gw, {c: 0.0 for c in dp.managed})
    assert low.factor() == cp.SeasonLevel.LOW


def test_a_low_season_no_longer_waits_forever():
    # Training seasons spike to 20 at GW15; the season being played runs at half level, so its spike is 10
    logs = [_log(s, {15: {"3xc": 20.0}}) for s in ("a", "b")]
    rel = cp.DPPolicy(logs, smooth=0, relative=True)
    gains = {c: 0.5 for c in rel.managed}
    level = cp.SeasonLevel(rel)
    for gw in range(2, 15):
        level.update(gw, gains)
    scaled = {"3xc": 10.0 / level.factor()}
    assert scaled["3xc"] > 10.0
    assert rel.choose(15, cp.CHIPS, scaled) == "3xc"



def test_calibration_recovers_what_projections_earned():
    rows = []
    for gw in range(2, 39):
        g = float(gw % 7)
        rows.append(_row(gw, {c: g for c in cp.CHIPS}, real={c: 2 + 0.5 * g for c in cp.CHIPS}))
    dp = cp.DPPolicy([{"season": "a", "rows": rows}], smooth=0, calibrate=True)
    a, b = dp.calib["3xc"]
    assert abs(a - 2.0) < 1e-6 and abs(b - 0.5) < 1e-6
    assert abs(dp.value("3xc", 10.0) - 7.0) < 1e-6
    plain = cp.DPPolicy([{"season": "a", "rows": rows}], smooth=0)
    assert plain.value("3xc", 10.0) == 10.0 and not plain.calib


def test_calibration_stops_waiting_for_spikes_that_never_paid():
    # Training seasons spike to 20 at GW15 on paper, but spikes earned no more than an ordinary week
    def season(name):
        rows = []
        for gw in range(2, 39):
            g = 20.0 if gw == 15 else 4.0
            rows.append(_row(gw, {c: g for c in cp.CHIPS}, real={c: 4 for c in cp.CHIPS}))
        return {"season": name, "rows": rows}
    logs = [season("a"), season("b")]
    raw = cp.DPPolicy(logs, smooth=0, chips=["3xc"])
    cal = cp.DPPolicy(logs, smooth=0, chips=["3xc"], calibrate=True)
    assert raw.keep_value(5, ["3xc"], "3xc") == 20.0                   # raw values keeping it at the paper spike
    assert cal.keep_value(5, ["3xc"], "3xc") == 4.0                    # calibrated: what spikes really earned
    assert cal.calib["3xc"][1] == 0.0                                  # projections said nothing about outcomes
    assert raw.choose(10, ["3xc"], {"3xc": 8.0}) is None               # raw waits for the 20 on paper


def test_relative_and_calibrate_are_separate():
    import pytest
    with pytest.raises(ValueError):
        cp.DPPolicy([_log("a", {})], relative=True, calibrate=True)



def test_planner_constants_for_the_models_path():
    import pytest
    got = cp.parse_set(["TRANSFER_MARGIN=0.5", "MAX_HITS_PER_GW=0", "DECAY=1"])
    assert got == {"TRANSFER_MARGIN": 0.5, "MAX_HITS_PER_GW": 0, "DECAY": 1.0}
    assert isinstance(got["MAX_HITS_PER_GW"], int)
    with pytest.raises(SystemExit):
        cp.parse_set(["NOT_A_CONSTANT=1"])
