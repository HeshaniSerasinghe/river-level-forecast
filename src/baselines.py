"""STEP 3. Simple models. The real model has to beat these."""
import json

import joblib
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.config import MODELS, RESULTS, SEED
from src.features import FEATURES, make_training_table
from src.model import rmse, split


def main():
    train, val, _ = split(make_training_table())     # the test set is not touched here
    numbers = [f for f in FEATURES if f != "station_code"]
    ridge = make_pipeline(
        make_column_transformer(
            (OneHotEncoder(handle_unknown="ignore"), ["station_code"]),
            (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers)),
        Ridge(alpha=10.0))
    tree = DecisionTreeRegressor(max_depth=8, min_samples_leaf=50, random_state=SEED)

    scores = {"No change": rmse(val["target"], 0 * val["target"])}
    for name, model in (("Ridge regression", ridge), ("Decision tree", tree)):
        model.fit(train[FEATURES], train["target"])
        scores[name] = rmse(val["target"], model.predict(val[FEATURES]))
        joblib.dump(model, MODELS / f"baseline_{name.split()[0].lower()}.joblib")
    print(f"train rows {len(train):,} | validation rows {len(val):,}")
    print("Validation RMSE in metres:")
    print(pd.Series(scores).round(4).to_string())
    (RESULTS / "baseline_validation.json").write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
