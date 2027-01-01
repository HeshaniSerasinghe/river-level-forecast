"""Checks on the trained model and the app. These do not need the internet."""
import json

import numpy as np
import pandas as pd
import pytest
import requests
from streamlit.testing.v1 import AppTest

from src.config import RESULTS, ROOT
from src.features import FEATURES, load_dataset, make_features
from src.manual import manual_tables, rain_history
from src.model import load_models, predict


def open_app(page):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    app.session_state["page"] = page
    return app.run()


def test_typed_readings_give_the_right_inputs():
    stations = load_dataset()[3]
    end = pd.Timestamp("2026-12-01 08:00")
    points = {"Hanwella": {0: 5.0, 1: 4.8, 3: 4.4, 6: 4.0, 24: 3.0}, "Glencourse": {0: 12, 3: 11, 6: 10}}
    levels, rain = manual_tables(points, (30, 60, 90), end)
    rows = make_features(levels, rain, stations)
    row = rows[rows.station == "Hanwella"].iloc[-1]
    assert row["timestamp"] == end and row["level"] == 5.0
    assert row["change_6h"] == pytest.approx(1.0) and row["change_24h"] == pytest.approx(2.0)
    assert row["up_change_6h"] == pytest.approx(2.0)
    assert [round(row[f"rain_{h}h"]) for h in (3, 24, 72)] == [30, 60, 90]
    assert not row[FEATURES].isna().any()


def test_impossible_rain_is_refused():
    with pytest.raises(ValueError):
        rain_history(50, 20, 90, pd.Timestamp("2026-12-01"))


def test_predictions_are_sensible():
    levels, rain, _, stations = load_dataset()
    rows = make_features(levels.tail(48), rain.tail(150), stations)
    result = predict(load_models(), rows[rows["has_reading"]].groupby("station").tail(1))
    assert np.isfinite(result[["predicted", "low", "high"]].to_numpy()).all()
    assert ((result["low"] <= result["predicted"]) & (result["predicted"] <= result["high"])).all()
    assert (result["predicted"] - result["level"]).abs().max() < 10


def test_ensemble_beats_every_baseline():
    scores = json.loads((RESULTS / "metrics.json").read_text())["scores"]
    for baseline in ("No change", "Ridge regression", "Decision tree"):
        assert scores["Ensemble"]["RMSE_m"] < scores[baseline]["RMSE_m"]


def test_past_page_shows_prediction_and_real_level():
    app = open_app("Replay a past day")
    assert not app.exception
    assert any("What really happened" in box.value for box in app.info)


def test_typed_page_predicts():
    app = open_app("Type my own readings")
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert any(m.label == "Expected change" for m in app.metric)


def test_every_gauge_opens():
    app = open_app("Replay a past day")
    for name in ("Glencourse", "Nagalagam Street", "Norwood", "Kalawellawa (Millakanda)"):
        app.selectbox[0].set_value(name).run()
        assert not app.exception


def test_live_page_survives_no_internet(monkeypatch):
    def offline(*args, **kwargs):
        raise requests.ConnectionError("no internet")
    monkeypatch.setattr(requests, "get", offline)
    app = open_app("Live now")
    assert not app.exception
    assert "Could not reach" in app.error[0].value
