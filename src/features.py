"""Turn water levels and rainfall into model inputs.

Training and the app both use this file, so they can never disagree.
Rule: a row for hour T may only use information from hour T or earlier.
"""
import pandas as pd

from src.clean import false_zeros
from src.config import DATA, HORIZON

LEVEL_LAGS = (1, 2, 3, 6, 12, 24)
RAIN_WINDOWS = (3, 6, 12, 24, 72)
FEATURES = (["station_code", "level", "to_alert", "hour"]
            + [f"change_{h}h" for h in LEVEL_LAGS]
            + ["below_24h_high", "above_24h_low"]
            + [f"rain_{h}h" for h in RAIN_WINDOWS]
            + ["up_change_3h", "up_change_6h", "up_to_alert", "up_rain_12h"])


def make_features(levels, rain, stations):
    """One row per station and hour. `levels` and `rain` are hour x station tables."""
    fresh = levels.mask(false_zeros(levels))
    filled = fresh.ffill(limit=3)                 # bridge gaps of up to 3 hours
    totals = {h: rain.rolling(h).sum().reindex(levels.index) for h in RAIN_WINDOWS}
    info = stations.set_index("station")
    alert = info["alert_level_m"]
    codes = {name: number for number, name in enumerate(stations["station"])}

    tables = []
    for name in info.index[info["modelled"]]:
        if name not in filled:
            continue
        level = filled[name]
        row = {"station_code": codes[name], "level": level,
               "to_alert": alert[name] - level, "hour": levels.index.hour}
        for h in LEVEL_LAGS:
            row[f"change_{h}h"] = level - level.shift(h)
        last_day = level.rolling(24, min_periods=6)
        row["below_24h_high"] = last_day.max() - level
        row["above_24h_low"] = level - last_day.min()
        for h in RAIN_WINDOWS:
            row[f"rain_{h}h"] = totals[h][name]
        # Upstream gauges: take the most worrying one.
        upstream = [u for u in str(info.at[name, "upstream"]).split(";") if u in filled]
        if upstream:
            up = filled[upstream]
            row["up_change_3h"] = (up - up.shift(3)).max(axis=1)
            row["up_change_6h"] = (up - up.shift(6)).max(axis=1)
            row["up_to_alert"] = (alert[upstream] - up).min(axis=1)
            row["up_rain_12h"] = totals[12][upstream].max(axis=1)
        table = pd.DataFrame(row, index=levels.index)
        table["station"] = name
        table["has_reading"] = fresh[name].notna()
        tables.append(table)
    result = pd.concat(tables).rename_axis("timestamp").reset_index()
    result = result.reindex(columns=["timestamp", "station", "has_reading"] + FEATURES)
    result[FEATURES] = result[FEATURES].astype(float)
    return result


def load_dataset():
    """Read the published dataset back into hour x station tables."""
    stations = pd.read_csv(DATA / "stations.csv", keep_default_na=False)
    table = pd.read_csv(DATA / "river_levels_hourly.csv.gz", parse_dates=["timestamp"])
    pivot = lambda column: table.pivot(index="timestamp", columns="station", values=column)
    return pivot("water_level_m"), pivot("rain_mm"), pivot("quality"), stations


def make_training_table():
    """Features plus the answer: how much the level changes in 6 hours."""
    levels, rain, quality, stations = load_dataset()
    table = make_features(levels, rain, stations)
    correct = levels.where(quality == "ok")       # never use a faulty value as an answer
    future = correct.shift(-HORIZON).stack().dropna().rename("future_level")
    table = table.merge(future, left_on=["timestamp", "station"], right_index=True)
    table["target"] = table["future_level"] - table["level"]
    keep = table["has_reading"] & table["change_24h"].notna() & table["rain_72h"].notna()
    info = stations.set_index("station")
    for column in ("alert_level_m", "minor_flood_level_m", "major_flood_level_m"):
        table[column] = table["station"].map(info[column])
    return table[keep].sort_values(["timestamp", "station"]).reset_index(drop=True)
