"""Checks on the data rules and the model inputs.   Run with:  python -m pytest"""
import numpy as np
import pandas as pd
import pytest

from src import live
from src.clean import false_zeros
from src.config import HORIZON, TEST_START, TRAIN_END, VAL_END, VAL_START
from src.features import load_dataset, make_features


@pytest.fixture(scope="module")
def data():
    return load_dataset()


def test_features_never_use_the_future(data):
    """Changing everything after hour T must not change the inputs at hour T."""
    levels, rain, _, stations = data
    now = pd.Timestamp("2026-10-10 12:00")
    levels = levels.loc["2026-10-05":"2026-10-12"]
    rain = rain.loc["2026-10-01":"2026-10-12"]
    before = make_features(levels, rain, stations)
    levels2, rain2 = levels.copy(), rain.copy()
    levels2.loc[levels2.index > now] = 99.0
    rain2.loc[rain2.index > now] = 99.0
    after = make_features(levels2, rain2, stations)
    pd.testing.assert_frame_equal(before[before.timestamp <= now], after[after.timestamp <= now])


def test_time_periods_do_not_overlap():
    gap = pd.Timedelta(hours=HORIZON)
    assert pd.Timestamp(TRAIN_END) + gap < pd.Timestamp(VAL_START)
    assert pd.Timestamp(VAL_END) + gap < pd.Timestamp(TEST_START)


def test_false_zero_rule():
    levels = pd.DataFrame({"a": [1.0, 0.0, 0.0, 1.1], "b": [0.1, 0.0, 0.0, 0.1]})
    assert false_zeros(levels)["a"].tolist() == [False, True, True, False]
    assert not false_zeros(levels)["b"].any()


def test_nagalagam_street_is_changed_from_feet(monkeypatch):
    row = {"EditDate": 1798648372889, "alertpull": 4.0, "minorpull": 5.0, "majorpull": 7.0}

    class Reply:
        def raise_for_status(self): pass
        def json(self):
            return {"features": [{"attributes": {"gauge": "Nagalagam Street", "water_level": 10.0, **row}},
                                 {"attributes": {"gauge": "Hanwella", "water_level": 10.0, **row}}]}
    monkeypatch.setattr(live.requests, "get", lambda *a, **k: Reply())
    levels = live.latest_levels()
    assert levels["Nagalagam Street"].iloc[-1] == pytest.approx(3.048)
    assert levels["Hanwella"].iloc[-1] == 10.0
    assert levels.index[-1] == pd.Timestamp("2026-12-30 22:00")     # Sri Lankan time


def test_dataset_is_complete(data):
    levels, rain, quality, stations = data
    assert len(stations) == 39 and stations["modelled"].sum() == 36
    assert rain.notna().all().all()
    assert (levels.index.to_series().diff().dropna() == pd.Timedelta("1h")).all()
    assert (quality == "ok").sum().sum() > 300_000
    limits = stations[["alert_level_m", "minor_flood_level_m", "major_flood_level_m"]]
    assert np.all(np.diff(limits.to_numpy(), axis=1) > 0)
