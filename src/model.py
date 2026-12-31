"""Shared helpers: split the data, save and load models, make predictions."""
import json

import lightgbm as lgb
import numpy as np
from catboost import CatBoostRegressor

from src.config import MODELS, TEST_START, TRAIN_END, VAL_END, VAL_START
from src.features import FEATURES


def split(table):
    """Split by time. Shuffling would leak the future into training."""
    time = table["timestamp"]
    train = table[time <= TRAIN_END]
    val = table[(time >= VAL_START) & (time <= VAL_END)]
    test = table[time >= TEST_START]
    return train, val, test


def rmse(actual, predicted):
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def catboost_input(table):
    """CatBoost wants the station code as a whole number, not a decimal."""
    return table[FEATURES].astype({"station_code": int})


def load_models():
    cat = CatBoostRegressor()
    cat.load_model(str(MODELS / "catboost.cbm"))
    return {"lightgbm": lgb.Booster(model_file=str(MODELS / "lightgbm.txt")),
            "low": lgb.Booster(model_file=str(MODELS / "lightgbm_low.txt")),
            "high": lgb.Booster(model_file=str(MODELS / "lightgbm_high.txt")),
            "catboost": cat,
            "weight": json.loads((MODELS / "ensemble.json").read_text())["lightgbm_weight"]}


def predict(models, table):
    """Add the predicted level, and a low-to-high range, to each row."""
    result = table.copy()
    light = models["lightgbm"].predict(table[FEATURES])
    cat = models["catboost"].predict(catboost_input(table))
    weight = models["weight"]
    result["pred_lightgbm"] = result["level"] + light
    result["pred_catboost"] = result["level"] + cat
    result["predicted"] = result["level"] + weight * light + (1 - weight) * cat
    low = result["level"] + models["low"].predict(table[FEATURES])
    high = result["level"] + models["high"].predict(table[FEATURES])
    result["low"] = np.minimum(low, result["predicted"])
    result["high"] = np.maximum(high, result["predicted"])
    return result
