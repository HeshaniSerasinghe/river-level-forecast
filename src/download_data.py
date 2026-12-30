"""STEP 1. Download the raw data into data/raw/. Files already there are kept."""
import json
import time

import pandas as pd
import requests

from src.config import ARCHIVE_URL, DATA_END, RAIN_ARCHIVE_URL, RAIN_START, RAW
from src.live import fetch_gauge_rows


def download(url, path):
    if path.exists():
        print("already have", path.name)
        return
    print("downloading", path.name)
    reply = requests.get(url, timeout=180)
    reply.raise_for_status()
    path.write_bytes(reply.content)


def download_thresholds(path):
    """Official alert and flood levels, taken from the live service."""
    if path.exists():
        print("already have", path.name)
        return
    print("downloading", path.name)
    rows = fetch_gauge_rows(days=7).dropna(subset=["alertpull"])
    rows = rows.drop_duplicates("station")[["station", "alertpull", "minorpull", "majorpull"]]
    rows.columns = ["station", "alert_level_m", "minor_flood_level_m", "major_flood_level_m"]
    rows.sort_values("station").round(4).to_csv(path, index=False)


def download_rain(stations, path):
    """Hourly rainfall at each gauge. Two batches, to respect the free limit."""
    if path.exists():
        print("already have", path.name)
        return
    parts = []
    for start in range(0, len(stations), 20):
        batch = stations[start:start + 20]
        if start:
            print("  waiting 60 seconds (free limit is 600 call-units a minute)")
            time.sleep(60)
        print(f"downloading rainfall for {len(batch)} gauges")
        for attempt in range(4):
            reply = requests.get(RAIN_ARCHIVE_URL, timeout=120, params={
                "latitude": ",".join(str(round(s["lat_lng"][0], 4)) for s in batch),
                "longitude": ",".join(str(round(s["lat_lng"][1], 4)) for s in batch),
                "start_date": RAIN_START, "end_date": DATA_END[:10],
                "hourly": "precipitation", "timezone": "Asia/Colombo"})
            if reply.ok:
                break
            print("  service busy, trying again in 60 seconds:", reply.text[:120])
            time.sleep(60)
        reply.raise_for_status()
        for station, place in zip(batch, reply.json()):
            parts.append(pd.DataFrame({
                "station": station["name"], "timestamp": place["hourly"]["time"],
                "rain_mm": place["hourly"]["precipitation"]}))
    pd.concat(parts).to_csv(path, index=False)


if __name__ == "__main__":
    download(f"{ARCHIVE_URL}/all.json", RAW / "all.json")                       # 34 MB
    download(f"{ARCHIVE_URL}/static/stations.json", RAW / "stations.json")
    download(f"{ARCHIVE_URL}/static/rivers.json", RAW / "rivers.json")
    download_thresholds(RAW / "thresholds.csv")
    gauges = [s for s in json.loads((RAW / "stations.json").read_text(encoding="utf-8"))
              if s["name"] != "Ampara"]
    download_rain(gauges, RAW / "rain.csv")
    print("Done. Raw files:", sorted(p.name for p in RAW.iterdir()))
