# Data card: Sri Lanka hourly river water levels and rainfall

**Files:** `river_levels_hourly.csv` (383,760 rows) and `stations.csv` (39 rows)
**Period:** 15 November 2025 to 29 December 2026, Sri Lankan time.
Water levels start on 23 November 2025; the earlier rows hold rainfall only.

## Sources
| Data | Source | Licence |
|---|---|---|
| Water levels | Irrigation Department of Sri Lanka, Hydrology and Disaster Management Division. Collected hourly in the public archive github.com/nuuuwan/lk_irrigation | MIT (archive) |
| Alert and flood levels | Irrigation Department live gauge service (ArcGIS) | Public service |
| Rainfall | Open-Meteo historical weather API (open-meteo.com) | CC BY 4.0 |

## Records
- 341,682 hourly water level values from 39 gauges in 18 river basins
- 42,078 hours without a reading, 32 false zeros, 185 one-hour spikes
- 36 gauges are used for the model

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
