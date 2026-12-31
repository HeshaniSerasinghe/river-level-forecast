"""STEP 4. Search for good settings with Optuna.

Run once for each model:   python -m src.tune lightgbm
                           python -m src.tune catboost
"""
import json
import sys

import lightgbm as lgb
import optuna
from catboost import CatBoostRegressor

from src.config import RESULTS, SEED, THREADS
from src.features import FEATURES, make_training_table
from src.model import catboost_input, rmse, split

TRIALS = 20


def lightgbm_score(trial, train, val):
    params = {
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 127, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 300, log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 50, log=True)}
    model = lgb.LGBMRegressor(n_estimators=1000, subsample_freq=1, n_jobs=THREADS,
                              random_state=SEED, verbose=-1, **params)
    model.fit(train[FEATURES], train["target"], categorical_feature=["station_code"],
              eval_X=val[FEATURES], eval_y=val["target"],
              callbacks=[lgb.early_stopping(50, verbose=False)])
    return rmse(val["target"], model.predict(val[FEATURES]))


def catboost_score(trial, train, val):
    params = {
        "learning_rate": trial.suggest_float("learning_rate", 0.04, 0.2, log=True),
        "depth": trial.suggest_int("depth", 4, 8),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 50, log=True),
        "random_strength": trial.suggest_float("random_strength", 0.1, 5, log=True),
        "rsm": trial.suggest_float("rsm", 0.5, 1.0)}
    model = CatBoostRegressor(iterations=1000, cat_features=["station_code"], verbose=0,
                              early_stopping_rounds=50, random_seed=SEED,
                              thread_count=THREADS, allow_writing_files=False, **params)
    model.fit(catboost_input(train), train["target"], eval_set=(catboost_input(val), val["target"]))
    return rmse(val["target"], model.predict(catboost_input(val)))


def main(name):
    train, val, _ = split(make_training_table())
    # Hours next to each other are almost identical, so every third hour is
    # enough to compare settings and makes the search about three times faster.
    train = train[train["timestamp"].dt.hour % 3 == 0]
    score = {"lightgbm": lightgbm_score, "catboost": catboost_score}[name]
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(lambda trial: score(trial, train, val), n_trials=TRIALS,
                   callbacks=[lambda s, t: print(f"{name} trial {t.number + 1}/{TRIALS} "
                                                 f"RMSE {t.value:.4f} best {s.best_value:.4f}",
                                                 flush=True)])
    study.trials_dataframe().to_csv(RESULTS / f"tuning_{name}.csv", index=False)
    best = {"validation_rmse": study.best_value, "params": study.best_params}
    (RESULTS / f"best_{name}.json").write_text(json.dumps(best, indent=2))
    print("best settings:", json.dumps(best, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
