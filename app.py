"""River level forecast app.   Start it with:  streamlit run app.py"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import HORIZON, TEST_START
from src.features import load_dataset, make_features
from src.live import latest_levels, latest_rain
from src.manual import manual_tables
from src.model import load_models, predict

BLUE, INK, GREY = "#257de0", "#191919", "#666666"
STATUSES = [("Normal", "🟢", "#0aac23"), ("Alert", "🟡", "#fbb315"),
            ("Minor flood", "🟠", "#f18a59"), ("Major flood", "🔴", "#dc3c3d")]
LIVE, TYPED, PAST = "Live now", "Type my own readings", "Replay a past day"

st.set_page_config(page_title="River level forecast, Sri Lanka", page_icon="🌊")


@st.cache_resource
def get_models():
    return load_models()


@st.cache_data
def get_dataset():
    return load_dataset()


@st.cache_data(ttl=600, show_spinner="Getting the newest readings...")
def get_live():
    stations = get_dataset()[3]
    return latest_levels(), latest_rain(stations)


def status_of(level, gauge):
    """0 = normal, 1 = alert, 2 = minor flood, 3 = major flood."""
    limits = ("alert_level_m", "minor_flood_level_m", "major_flood_level_m")
    return sum(level >= gauge[limit] for limit in limits)


def draw_chart(history, row, gauge, real=None):
    """The last 24 hours, the prediction with its range, and the warning levels."""
    when = row["timestamp"] + pd.Timedelta(hours=HORIZON)
    fig = go.Figure()
    fig.add_scatter(x=history.index, y=history, mode="lines", name="Measured",
                    line=dict(color=INK, width=2), hovertemplate="%{x|%d %b %H:%M}: %{y:.2f} m")
    fig.add_scatter(x=[row["timestamp"], when], y=[row["level"], row["predicted"]], mode="lines",
                    line=dict(color=BLUE, width=2, dash="dot"), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=[when], y=[row["predicted"]], mode="markers", name="Predicted",
                    marker=dict(color=BLUE, size=12),
                    error_y=dict(type="data", symmetric=False, thickness=2, width=8,
                                 array=[row["high"] - row["predicted"]],
                                 arrayminus=[row["predicted"] - row["low"]]),
                    hovertemplate="%{x|%d %b %H:%M}: %{y:.2f} m")
    if real is not None:
        fig.add_scatter(x=[when], y=[real], mode="markers", name="What really happened",
                        marker=dict(color=INK, size=12, symbol="x"),
                        hovertemplate="%{x|%d %b %H:%M}: %{y:.2f} m")
    top = max(history.max(), row["high"], real if real is not None else row["high"])
    for number, column in enumerate(("alert_level_m", "minor_flood_level_m",
                                     "major_flood_level_m"), start=1):
        if number == 1 or gauge[column] < top * 1.15:
            fig.add_hline(y=gauge[column], line=dict(color=STATUSES[number][2], width=1.5, dash="dash"),
                          annotation_text=f"{STATUSES[number][0]} level {gauge[column]:.2f} m",
                          annotation_position="top left", annotation_font_color=GREY,
                          annotation_bgcolor="rgba(255,255,255,0.85)")
    fig.update_layout(height=360, margin=dict(l=0, r=0, t=30, b=0), yaxis_title="Water level (m)",
                      legend=dict(orientation="h", y=-0.15), plot_bgcolor="white")
    fig.update_yaxes(gridcolor="#ececec")
    st.plotly_chart(fig, width="stretch")


def show_result(row, gauge, history, real=None):
    expected, worst = status_of(row["predicted"], gauge), status_of(row["high"], gauge)
    label, icon, colour = STATUSES[expected]
    when = row["timestamp"] + pd.Timedelta(hours=HORIZON)
    with st.container(border=True):
        st.markdown(f"<div style='border-left:6px solid {colour};padding-left:14px;margin-bottom:14px'>"
                    f"<div>Expected at {when:%H:%M on %d %B}</div>"
                    f"<div style='font-size:2rem;font-weight:700'>{row['predicted']:.2f} m "
                    f"&nbsp;{icon} {label}</div>"
                    f"<div>Likely between {row['low']:.2f} m and {row['high']:.2f} m</div></div>",
                    unsafe_allow_html=True)
    if worst > expected:
        st.warning(f"The top of the range reaches the **{STATUSES[worst][0].lower()}** level "
                   f"at this gauge, so keep watching it.")
    now, change, room = st.columns(3)
    now.metric("Level now", f"{row['level']:.2f} m")
    change.metric("Expected change", f"{row['predicted'] - row['level']:+.2f} m")
    room.metric("Alert level", f"{gauge['alert_level_m']:.2f} m")
    if real is not None:
        st.info(f"What really happened: **{real:.2f} m** ({STATUSES[status_of(real, gauge)][0]}). "
                f"The prediction was off by {abs(real - row['predicted']):.2f} m.")
    draw_chart(history, row, gauge, real)


def live_page(name, gauge, stations):
    try:
        levels, rain = get_live()
    except Exception as problem:
        st.error("Could not reach the live services. Check the internet connection, or use "
                 f"“{PAST}”, which works offline.")
        st.caption(f"Details: {type(problem).__name__}")
        return
    rows = make_features(levels, rain, stations)
    rows = rows[rows["has_reading"] & rows["rain_72h"].notna()]
    rows = predict(get_models(), rows.groupby("station").tail(1)).set_index("station")
    if name in rows.index:
        row = rows.loc[name]
        st.caption(f"Newest reading: {row['timestamp']:%d %B %Y, %H:00 hour}. "
                   "Source: Irrigation Department of Sri Lanka.")
        show_result(row, gauge, levels[name].loc[:row["timestamp"]].dropna().tail(24))
    else:
        st.warning("This gauge has not sent a reading in the last two days.")

    st.subheader("All gauges")
    info = stations.set_index("station").loc[rows.index]
    expected = [status_of(p, info.loc[s]) for s, p in rows["predicted"].items()]
    table = pd.DataFrame({
        "Gauge": rows.index, "River": info["river"].values,
        "Read at": rows["timestamp"].dt.strftime("%d %b %H:00").values,
        "Now (m)": rows["level"].round(2).values,
        f"In {HORIZON} hours (m)": rows["predicted"].round(2).values,
        "Alert level (m)": info["alert_level_m"].round(2).values,
        "Expected": [f"{STATUSES[e][1]} {STATUSES[e][0]}" for e in expected],
        "gap": (info["alert_level_m"] - rows["predicted"]).values})
    st.dataframe(table.sort_values("gap").drop(columns="gap"), hide_index=True, width="stretch")


def typed_page(name, gauge, stations):
    levels, _, _, _ = get_dataset()
    st.write("Enter readings for this gauge. The boxes start with the last values in the dataset.")
    known = levels.ffill(limit=12)
    upstream = [u for u in gauge["upstream"].split(";") if u]
    with st.form("readings"):
        hour = st.number_input("Hour of the newest reading (0 to 23)", 0, 23, 8)
        typed = {}
        st.markdown(f"**{name}: water level in metres**")
        for column, ago in zip(st.columns(5), (0, 1, 3, 6, 24)):
            typed[ago] = column.number_input("Now" if ago == 0 else f"{ago} h ago", -5.0, 30.0,
                                             round(float(known[name].iloc[-1 - ago]), 2), 0.05,
                                             key=f"{name}-{ago}")
        points = {name: typed}
        for other in upstream:
            st.markdown(f"**{other} (upstream): water level in metres**")
            points[other] = {}
            for column, ago in zip(st.columns(3), (0, 3, 6)):
                points[other][ago] = column.number_input(
                    "Now" if ago == 0 else f"{ago} h ago", -5.0, 30.0,
                    round(float(known[other].iloc[-1 - ago]), 2), 0.05, key=f"{name}-{other}-{ago}")
        st.markdown("**Rain at the gauge, in millimetres**")
        rain = [column.number_input(f"Last {h} hours", 0.0, 1000.0, value, 5.0)
                for column, h, value in zip(st.columns(3), (3, 24, 72), (5.0, 20.0, 40.0))]
        pressed = st.form_submit_button("Predict", type="primary")
    if not pressed:
        return
    end = pd.Timestamp.today().normalize() + pd.Timedelta(hours=int(hour))
    try:
        level_table, rain_table = manual_tables(points, rain, end)
    except ValueError as problem:
        st.error(str(problem))
        return
    seen = levels[name]
    if not seen.min() <= typed[0] <= seen.max():
        st.warning(f"This level is outside anything in the data ({seen.min():.2f} to "
                   f"{seen.max():.2f} m), so the prediction is less reliable.")
    rows = make_features(level_table, rain_table, stations)
    row = predict(get_models(), rows[rows["station"] == name].tail(1)).iloc[0]
    show_result(row, gauge, level_table[name])


def past_page(name, gauge, stations):
    levels, rain, quality, _ = get_dataset()
    st.write("Pick a time in November or December 2026. The model never saw these months in "
             "training. It gets only what was known at that hour.")
    last = levels.index.max() - pd.Timedelta(hours=HORIZON)
    first = pd.Timestamp(TEST_START)
    left, right = st.columns(2)
    day = left.date_input("Day", DEFAULT_TIME.date(), first.date(), last.date())
    hour = right.slider("Hour", 0, 23, DEFAULT_TIME.hour)
    now = min(pd.Timestamp(day) + pd.Timedelta(hours=hour), last)
    window = levels.loc[now - pd.Timedelta("48h"):now]       # nothing after "now"
    rows = make_features(window, rain.loc[now - pd.Timedelta("120h"):now], stations)
    row = rows[(rows["station"] == name) & (rows["timestamp"] == now)]
    if not row["has_reading"].any():
        st.warning("There is no reading for this gauge at that hour. Try the hour before or after.")
        return
    later = now + pd.Timedelta(hours=HORIZON)
    real = levels.at[later, name] if quality.at[later, name] == "ok" else None
    show_result(predict(get_models(), row).iloc[0], gauge, window[name].dropna().tail(24), real)


# A real flood from the test months, so the page opens on something worth seeing.
DEFAULT_STATION, DEFAULT_TIME = "Panadugama", pd.Timestamp("2026-12-06 17:00")

st.title("River level forecast")
st.write(f"The water level {HORIZON} hours from now, at 36 river gauges in Sri Lanka.")
all_stations = get_dataset()[3]
choices = all_stations[all_stations["modelled"]].set_index("station")
page = st.segmented_control("Where should the readings come from?", [LIVE, TYPED, PAST],
                            default=LIVE, required=True, key="page")
chosen = st.selectbox("Gauge", choices.index, index=choices.index.get_loc(DEFAULT_STATION),
                      format_func=lambda s: f"{s} ({choices.at[s, 'river']})")
{LIVE: live_page, TYPED: typed_page, PAST: past_page}[page](chosen, choices.loc[chosen], all_stations)
st.caption("Student project, not an official warning. In a flood, follow the Irrigation Department "
           "and the Disaster Management Centre. Rainfall data by Open-Meteo.com (CC BY 4.0).")
