"""STEP 6. Score everything on the test months (Nov - Dec 2026). Run once, at the end."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import HORIZON, MODELS, RESULTS, TEST_START
from src.features import FEATURES, make_training_table
from src.model import load_models, predict, rmse, split

BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#b9b9b9", "#191919"
plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9c9c9c", "axes.titlelocation": "left"})


def level_scores(test, predicted):
    """Skill = how much of the squared error of "no change" is removed (100% = perfect)."""
    actual, now = test["future_level"], test["level"]
    error = (predicted - actual).abs()
    moving = (actual - now).abs() > 0.3
    return {"MAE_m": round(float(error.mean()), 6),
            "RMSE_m": round(rmse(actual, predicted), 6),
            "skill_vs_no_change_%": round(100 * (1 - ((predicted - actual) ** 2).sum()
                                                    / ((now - actual) ** 2).sum()), 1),
            "MAE_when_level_moves_m": round(float(error[moving].mean()), 6)}


def warning_scores(test, predicted):
    """How well are NEW alerts caught: below alert level now, at or above it in 6 hours?"""
    below = test["level"] < test["alert_level_m"]
    happened = below & (test["future_level"] >= test["alert_level_m"])
    warned = below & (predicted >= test["alert_level_m"])
    hits = int((happened & warned).sum())
    return {"new_alert_hours": int(happened.sum()), "caught": hits,
            "caught_%": round(100 * hits / max(int(happened.sum()), 1), 1),
            "warnings_given": int(warned.sum()),
            "warnings_correct_%": round(100 * hits / max(int(warned.sum()), 1), 1)}


def main():
    _, _, test = split(make_training_table())
    models = load_models()
    test = predict(models, test)
    predictions = {"No change": test["level"]}
    for name, file in (("Ridge regression", "ridge"), ("Decision tree", "decision")):
        baseline = joblib.load(MODELS / f"baseline_{file}.joblib")
        predictions[name] = test["level"] + baseline.predict(test[FEATURES])
    predictions["LightGBM"] = test["pred_lightgbm"]
    predictions["CatBoost"] = test["pred_catboost"]
    predictions["Ensemble"] = test["predicted"]

    scores = pd.DataFrame({k: level_scores(test, p) for k, p in predictions.items()}).T
    warnings = pd.DataFrame({
        "Main prediction reaches alert level": warning_scores(test, test["predicted"]),
        "Top of range reaches alert level": warning_scores(test, test["high"])}).T
    inside = ((test["future_level"] >= test["low"]) & (test["future_level"] <= test["high"])).mean()
    metrics = {"horizon_hours": HORIZON, "test_rows": len(test),
               "test_period": [str(test.timestamp.min()), str(test.timestamp.max())],
               "stations": int(test.station.nunique()),
               "scores": scores.to_dict("index"), "warnings": warnings.to_dict("index"),
               "inside_range_%": round(100 * float(inside), 1)}
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    by_station = test.groupby("station").apply(lambda g: pd.Series({
        "rows": len(g), "no_change_MAE_m": (g.level - g.future_level).abs().mean(),
        "ensemble_MAE_m": (g.predicted - g.future_level).abs().mean()}))
    by_station["improvement_%"] = 100 * (1 - by_station.ensemble_MAE_m / by_station.no_change_MAE_m)
    by_station.round(3).sort_values("improvement_%").to_csv(RESULTS / "by_station.csv")

    print(scores.round(4).to_string(), "\n\n", warnings.to_string(), sep="")
    print(f"\nreal value inside the low-high range: {inside:.1%} (aim: 80%)")
    print(f"gauges where the ensemble beats no-change: "
          f"{(by_station['improvement_%'] > 0).sum()} of {len(by_station)}")
    write_results_page(scores, warnings, metrics)
    plot_models(scores)
    plot_event(test)
    plot_importance(models)


def write_results_page(scores, warnings, metrics):
    """The same numbers as a page that GitHub can show."""
    def as_table(frame, first):
        lines = ["| " + " | ".join([first, *frame.columns]) + " |", "|---" * (len(frame.columns) + 1) + "|"]
        lines += ["| " + " | ".join([name, *(f"{v:.4g}" for v in row)]) + " |"
                  for name, row in zip(frame.index, frame.to_numpy())]
        return "\n".join(lines)
    text = (f"# Results on the test months\n\n{metrics['test_rows']:,} predictions at "
            f"{metrics['stations']} gauges, {HORIZON} hours ahead, "
            f"{metrics['test_period'][0][:10]} to {metrics['test_period'][1][:10]}.\n\n"
            f"{as_table(scores, 'Model')}\n\nMAE = average error. RMSE punishes big errors more. "
            f"Skill = share of the squared error of \"No change\" that is removed.\n\n"
            f"## New alerts\n\n{as_table(warnings, 'Rule')}\n\n"
            f"The real level was inside the predicted range {metrics['inside_range_%']}% of the time "
            f"(aim: 80%).\n\n![Models](model_comparison.png)\n\n![Flood](flood_example.png)\n\n"
            f"![Inputs](feature_importance.png)\n")
    (RESULTS / "RESULTS.md").write_text(text, encoding="utf-8")


def plot_models(scores):
    values = scores["MAE_m"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    bars = ax.barh(values.index, values, height=0.6,
                   color=[BLUE if n == "Ensemble" else GREY for n in values.index])
    ax.bar_label(bars, fmt="%.3f m", padding=4)
    ax.set(title="Average error 6 hours ahead, test months (lower is better)")
    ax.xaxis.set_visible(False)
    ax.spines[["bottom", "left"]].set_visible(False)
    ax.tick_params(length=0)
    ax.margins(x=0.15)
    fig.tight_layout()
    fig.savefig(RESULTS / "model_comparison.png")


def plot_event(test):
    """The biggest rise of the test months, as the model saw it 6 hours before."""
    peak = test.loc[(test["future_level"] - test["alert_level_m"]).idxmax()]
    rows = test[test["station"] == peak["station"]].copy()
    rows["when"] = rows["timestamp"] + pd.Timedelta(hours=HORIZON)
    centre = peak["timestamp"]
    rows = rows[rows["when"].between(centre - pd.Timedelta("60h"), centre + pd.Timedelta("60h"))]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.fill_between(rows["when"], rows["low"], rows["high"], color=BLUE, alpha=0.15,
                    linewidth=0, label="Model range")
    ax.plot(rows["when"], rows["future_level"], color=INK, linewidth=2, label="Real level")
    ax.plot(rows["when"], rows["predicted"], color=BLUE, linewidth=2,
            label="Predicted 6 hours earlier")
    ax.axhline(peak["alert_level_m"], color=ORANGE, linewidth=1.2, linestyle="--",
               label="Alert level")
    ax.set(title=f"{peak['station']}: the highest flood of the test months", ylabel="Level (m)")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    ax.xaxis.set_major_locator(matplotlib.dates.DayLocator())
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(RESULTS / "flood_example.png")


def plot_importance(models):
    gain = models["lightgbm"].feature_importance("gain")
    share = pd.Series(100 * gain / gain.sum(), FEATURES).nlargest(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bars = ax.barh(share.index, share, height=0.6, color=BLUE)
    ax.bar_label(bars, fmt="%.0f%%", padding=4)
    ax.set(title="What the LightGBM model uses most (share of total gain)")
    ax.xaxis.set_visible(False)
    ax.spines[["bottom", "left"]].set_visible(False)
    ax.tick_params(length=0)
    ax.margins(x=0.12)
    fig.tight_layout()
    fig.savefig(RESULTS / "feature_importance.png")
    share.iloc[::-1].round(1).to_csv(RESULTS / "feature_importance.csv", header=["share_%"])


if __name__ == "__main__":
    main()
