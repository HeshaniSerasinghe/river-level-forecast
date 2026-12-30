"""Settings used by every other file. Change things here, not in the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
for folder in (RAW, MODELS, RESULTS):
    folder.mkdir(parents=True, exist_ok=True)

# --- Where the data comes from -------------------------------------------
# Irrigation Department gauge readings, archived every hour (MIT licence).
# The commit is fixed so that everyone who runs this gets the same data.
ARCHIVE_COMMIT = "be9150921ebcb34725c89be41ff10c3db795dc4e"
ARCHIVE_URL = f"https://raw.githubusercontent.com/nuuuwan/lk_irrigation/{ARCHIVE_COMMIT}/data"
# The Irrigation Department's own live service (about the last 7 days).
LIVE_URL = ("https://services3.arcgis.com/J7ZFXmR8rSmQ3FGf/arcgis/rest/services/"
            "gauges_2_view/FeatureServer/0/query")
# Hourly rainfall from Open-Meteo (CC BY 4.0, free for non-commercial use).
RAIN_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
RAIN_LIVE_URL = "https://api.open-meteo.com/v1/forecast"

RAIN_START = "2025-11-15"          # a week early, so 72-hour totals are ready
DATA_START = "2025-11-23 11:00"
DATA_END = "2026-12-29 23:00"

# --- The prediction task --------------------------------------------------
HORIZON = 6                        # hours ahead
TRAIN_END = "2026-08-30 23:00"     # train: Nov 2025 - Aug 2026 (has Ditwah)
VAL_START, VAL_END = "2026-09-01 00:00", "2026-10-30 23:00"   # tuning only
TEST_START = "2026-11-01 00:00"    # test: Nov - Dec 2026, used once
SEED = 42
THREADS = 4

FEET_TO_METRES = 0.3048
FEET_STATIONS = {"Nagalagam Street"}   # the only gauge reported in feet

# Ampara has no readings. The other three are read in daytime only (about 50%
# of hours), so a 6-hours-ahead target is often missing for them.
NOT_MODELLED = {"Ampara", "Galgamuwa", "Thanthirimale", "Weraganthota"}

# Which gauges are directly upstream (water passes them first).
UPSTREAM = {
    "Kithulgala": ["Norwood"],
    "Glencourse": ["Kithulgala", "Deraniyagala", "Holombuwa"],
    "Hanwella": ["Glencourse"],
    "Nagalagam Street": ["Hanwella"],
    "Ellagawa": ["Rathnapura"],
    "Kalawellawa (Millakanda)": ["Magura"],
    "Putupaula": ["Ellagawa", "Kalawellawa (Millakanda)"],
    "Peradeniya": ["Nawalapitiya"],
    "Manampitiya": ["Peradeniya", "Thaldena"],
    "Badalgama": ["Giriulla"],
    "Baddegama": ["Thawalama"],
    "Pitabeddara": ["Urawa"],
    "Panadugama": ["Pitabeddara"],
    "Thalgahagoda": ["Panadugama"],
    "Thanamalwila": ["Wellawaya", "Kuda Oya"],
}
