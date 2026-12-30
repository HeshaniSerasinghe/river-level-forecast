"""STEP 2. Clean the raw files into the dataset that gets published."""
import json

import numpy as np
import pandas as pd

from src.clean import false_zeros, find_spikes
from src.config import DATA, DATA_END, DATA_START, NOT_MODELLED, RAW, UPSTREAM
from src.live import to_hour


def load_stations():
    stations = pd.DataFrame(json.loads((RAW / "stations.json").read_text(encoding="utf-8")))
    rivers = pd.DataFrame(json.loads((RAW / "rivers.json").read_text(encoding="utf-8")))
    stations["basin"] = stations["river_name"].map(rivers.set_index("name")["basin_name"])
    stations["lat"] = [round(p[0], 4) for p in stations["lat_lng"]]
    stations["lon"] = [round(p[1], 4) for p in stations["lat_lng"]]
    stations = stations.rename(columns={"name": "station", "river_name": "river"})
    # The archive's flood levels differ from the official ones at a few gauges,
    # so the official live service is used for all of them.
    official = pd.read_csv(RAW / "thresholds.csv")
    stations = stations[["station", "river", "basin", "lat", "lon"]].merge(official, on="station")
    stations["upstream"] = [";".join(UPSTREAM.get(s, [])) for s in stations["station"]]
    stations["modelled"] = ~stations["station"].isin(NOT_MODELLED)
    return stations.sort_values("station").reset_index(drop=True)


def load_levels():
    """Hour x station table. The last reading in each hour is kept."""
    raw = pd.read_json(RAW / "all.json")
    print(f"raw readings: {len(raw):,} from {raw.station_name.nunique()} gauges")
    raw["timestamp"] = to_hour(raw["time_ut"], "s")
    raw = raw.sort_values("time_ut").drop_duplicates(["station_name", "timestamp"], keep="last")
    levels = raw.pivot(index="timestamp", columns="station_name", values="water_level_m")
    return levels.reindex(pd.date_range(DATA_START, DATA_END, freq="h"))


def main():
    stations = load_stations()
    levels = load_levels()[list(stations["station"])]
    zeros = false_zeros(levels)
    spikes = find_spikes(levels.mask(zeros))
    quality = np.select([levels.isna(), zeros, spikes], ["missing", "false_zero", "spike"], "ok")

    rain = pd.read_csv(RAW / "rain.csv", parse_dates=["timestamp"])
    rain = rain.pivot(index="timestamp", columns="station", values="rain_mm")

    # The rain table starts earlier than the levels, so keep its extra hours too.
    hours = rain.index
    table = pd.DataFrame({
        "timestamp": np.repeat(hours, len(stations)),
        "station": np.tile(stations["station"], len(hours)),
        "water_level_m": levels.reindex(hours).to_numpy().ravel().round(3),
        "rain_mm": rain[list(stations["station"])].to_numpy().ravel(),
        "quality": pd.DataFrame(quality, levels.index, levels.columns)
                     .reindex(hours).fillna("missing").to_numpy().ravel()})
    table.to_csv(DATA / "river_levels_hourly.csv", index=False)
    table.to_csv(DATA / "river_levels_hourly.csv.gz", index=False)
    stations.to_csv(DATA / "stations.csv", index=False)

    counts = table["quality"].value_counts()
    write_data_card(table, stations, counts)
    print(f"dataset rows: {len(table):,} | gauges: {len(stations)} "
          f"| modelled: {int(stations.modelled.sum())}")
    print(counts.to_string())


def write_data_card(table, stations, counts):
    with_level = table.dropna(subset=["water_level_m"])
    text = f"""# Data card: Sri Lanka hourly river water levels and rainfall

**Files:** `river_levels_hourly.csv` ({len(table):,} rows) and `stations.csv` ({len(stations)} rows)
**Period:** {table.timestamp.min():%d %B %Y} to {table.timestamp.max():%d %B %Y}, Sri Lankan time.
Water levels start on {with_level.timestamp.min():%d %B %Y}; the earlier rows hold rainfall only.

## Sources
| Data | Source | Licence |
|---|---|---|
| Water levels | Irrigation Department of Sri Lanka, Hydrology and Disaster Management Division. Collected hourly in the public archive github.com/nuuuwan/lk_irrigation | MIT (archive) |
| Alert and flood levels | Irrigation Department live gauge service (ArcGIS) | Public service |
| Rainfall | Open-Meteo historical weather API (open-meteo.com) | CC BY 4.0 |

## Records
- {len(with_level):,} hourly water level values from {len(stations)} gauges in {stations.basin.nunique()} river basins
- {int(counts.get("missing", 0)):,} hours without a reading, {int(counts.get("false_zero", 0)):,} false zeros, {int(counts.get("spike", 0)):,} one-hour spikes
- {int(stations.modelled.sum())} gauges are used for the model

## Columns: river_levels_hourly.csv
| Column | Meaning |
|---|---|
| timestamp | Start of the hour, Sri Lankan time |
| station | Gauge name |
| water_level_m | Last reading in that hour, in metres. Empty if there was none |
| rain_mm | Rainfall in the hour before the timestamp, in millimetres |
| quality | `ok`, `missing`, `false_zero` or `spike`. Faulty values are marked, not deleted |

## Columns: stations.csv
| Column | Meaning |
|---|---|
| station, river, basin | Names |
| lat, lon | Position in degrees |
| alert_level_m, minor_flood_level_m, major_flood_level_m | Official warning levels |
| upstream | Gauges directly upstream, separated by `;` |
| modelled | Whether the model covers this gauge |

## What was done to the data
1. Times were changed from UTC to Sri Lankan time and grouped by hour.
2. Nagalagam Street is reported in feet and was changed to metres.
3. Rainfall at each gauge's position was joined on.
4. Suspicious readings were marked in `quality`.

## Known limitations
- The archive began on 23 November 2025, so there is only about 13 months of data.
- Rainfall is a weather model estimate for the gauge's position, not a rain gauge reading, and does not cover the whole catchment.
- Dam and sluice gate releases are not recorded.
- Three gauges (Galgamuwa, Thanthirimale, Weraganthota) are read in daytime only.
- Water levels are measured from each gauge's own zero, so they cannot be compared between gauges.
- The fault rules are simple and will miss some errors.
"""
    (DATA / "DATA_CARD.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
