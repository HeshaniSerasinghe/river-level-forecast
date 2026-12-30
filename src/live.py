"""Read the newest gauge readings and rainfall from the internet."""
import pandas as pd
import requests

from src.config import FEET_STATIONS, FEET_TO_METRES, LIVE_URL, RAIN_LIVE_URL


def fetch_gauge_rows(days=2):
    """Download the last few days of readings from the Irrigation Department."""
    rows, offset = [], 0
    while True:
        reply = requests.get(LIVE_URL, timeout=30, params={
            "where": f"CreationDate >= CURRENT_TIMESTAMP - {days}",
            "outFields": "gauge,water_level,EditDate,alertpull,minorpull,majorpull",
            "orderByFields": "CreationDate DESC", "returnGeometry": "false",
            "resultOffset": offset, "resultRecordCount": 1000, "f": "json"})
        reply.raise_for_status()
        body = reply.json()
        page = [f["attributes"] for f in body.get("features", [])]
        rows += page
        offset += len(page)
        if not page or not body.get("exceededTransferLimit"):
            break
    if not rows:
        raise RuntimeError("The Irrigation Department service returned no readings.")
    table = pd.DataFrame(rows).rename(columns={"gauge": "station"})
    in_feet = table["station"].isin(FEET_STATIONS)
    columns = ["water_level", "alertpull", "minorpull", "majorpull"]
    table[columns] = table[columns].astype(float)
    table.loc[in_feet, columns] *= FEET_TO_METRES
    return table


def to_hour(series, unit):
    """Turn a UTC time number into a Sri Lankan clock hour."""
    times = pd.to_datetime(series, unit=unit, utc=True).dt.tz_convert("Asia/Colombo")
    return times.dt.tz_localize(None).dt.floor("h")


def latest_levels(days=2):
    """Hour x station table of live water levels in metres."""
    rows = fetch_gauge_rows(days).dropna(subset=["water_level"])
    rows["timestamp"] = to_hour(rows["EditDate"], "ms")
    rows = rows.sort_values("EditDate").drop_duplicates(["station", "timestamp"], keep="last")
    return rows.pivot(index="timestamp", columns="station", values="water_level").asfreq("h")


def latest_rain(stations):
    """Hour x station table of rainfall (mm) for the last 5 days."""
    reply = requests.get(RAIN_LIVE_URL, timeout=30, params={
        "latitude": ",".join(stations["lat"].astype(str)),
        "longitude": ",".join(stations["lon"].astype(str)),
        "hourly": "precipitation", "past_days": 5, "forecast_days": 1,
        "timezone": "Asia/Colombo"})
    reply.raise_for_status()
    return pd.DataFrame({
        name: pd.Series(place["hourly"]["precipitation"],
                        index=pd.to_datetime(place["hourly"]["time"]), dtype=float)
        for name, place in zip(stations["station"], reply.json())})
