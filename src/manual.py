"""Turn numbers typed into the app into the same tables the model was trained on."""
import numpy as np
import pandas as pd


def level_history(points, end):
    """points = {hours ago: level}. Hours in between are filled with a straight line."""
    ago = sorted(points)
    hours = np.arange(24, -1, -1)
    values = np.interp(hours, ago, [points[a] for a in ago])
    return pd.Series(values, index=end - pd.to_timedelta(hours, unit="h"))


def rain_history(last_3h, last_24h, last_72h, end):
    """Spread each rainfall total evenly over the hours it covers."""
    if not 0 <= last_3h <= last_24h <= last_72h:
        raise ValueError("Rainfall must not go down as the period gets longer: "
                         "the 72-hour total includes the 24-hour and 3-hour rain.")
    hours = np.arange(72, 0, -1)                  # 1 = the hour that just ended
    per_hour = np.where(hours <= 3, last_3h / 3,
                        np.where(hours <= 24, (last_24h - last_3h) / 21,
                                 (last_72h - last_24h) / 48))
    return pd.Series(per_hour, index=end - pd.to_timedelta(hours - 1, unit="h"))


def manual_tables(levels, rain, end):
    """levels = {station: points}, rain = (3 h, 24 h, 72 h). Upstream gets the same rain."""
    level_table = pd.DataFrame({name: level_history(p, end) for name, p in levels.items()})
    rain_series = rain_history(*rain, end)
    return level_table, pd.DataFrame({name: rain_series for name in levels})
