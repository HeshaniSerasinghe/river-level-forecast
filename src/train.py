"""STEP 5. Train the final models with the best settings, on all training hours."""
import json

import lightgbm as lgb
import numpy as np
from catboost import CatBoostRegressor

from src.config import MODELS, RESULTS, SEED, THREADS
from src.features import FEATURES, make_training_table
from src.model import catboost_input, rmse, split


def best_params(name):
    return json.loads((RESULTS / f"best_{name}.json").read_text())["params"]


def fit_lightgbm(train, val, **extra):
    model = lgb.LGBMRegressor(n_estimators=2000, subsample_freq=1, n_jobs=THREADS,
                              random_state=SEED, verbose=-1, **best_params("lightgbm"), **extra)
    return model.fit(train[FEATURES], train["target"], categorical_feature=["station_code"],
                     eval_X=val[FEATURES], eval_y=val["target"],
                     callbacks=[lgb.early_stopping(80, verbose=False)])


def main():
    train, val, _ = split(make_training_table())

    light = fit_lightgbm(train, val)
    light.booster_.save_model(MODELS / "lightgbm.txt")
    print("LightGBM trees:", light.best_iteration_)

    cat = CatBoostRegressor(iterations=2000, cat_features=["station_code"], verbose=0,
                            early_stopping_rounds=80, random_seed=SEED, thread_count=THREADS,
                            allow_writing_files=False, **best_params("catboost"))
    cat.fit(catboost_input(train), train["target"], eval_set=(catboost_input(val), val["target"]))
    cat.save_model(str(MODELS / "catboost.cbm"))
    print("CatBoost trees:", cat.tree_count_)

    # Voting ensemble: find the mix of the two that does best on validation.
    light_val = light.predict(val[FEATURES])
    cat_val = cat.predict(catboost_input(val))
    weights = np.arange(0, 1.01, 0.05)
    errors = [rmse(val["target"], w * light_val + (1 - w) * cat_val) for w in weights]
    weight = round(float(weights[int(np.argmin(errors))]), 2)
    scores = {"LightGBM": rmse(val["target"], light_val),
              "CatBoost": rmse(val["target"], cat_val), "Ensemble": min(errors)}
    (MODELS / "ensemble.json").write_text(json.dumps(
        {"lightgbm_weight": weight, "validation_rmse": scores}, indent=2))
    print(f"ensemble = {weight:.0%} LightGBM + {1 - weight:.0%} CatBoost")
    print("validation RMSE:", {k: round(v, 4) for k, v in scores.items()})

    # Two extra models give a range: 8 in 10 real values should fall inside it.
    for name, level in (("low", 0.1), ("high", 0.9)):
        model = fit_lightgbm(train, val, objective="quantile", alpha=level)
        model.booster_.save_model(MODELS / f"lightgbm_{name}.txt")
        print(f"range model '{name}' trees:", model.best_iteration_)


if __name__ == "__main__":
    main()
