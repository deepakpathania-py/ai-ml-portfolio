"""How long will my taxi take? A demo built on the NYC taxi trip duration project.

    streamlit run app.py
"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from predictor import ASSETS, DAYS, Predictor

BLUE, ORANGE, GREY, MUTED = "#257de0", "#f47230", "#b8b8b8", "#666666"
REPO = "https://github.com/deepakpathania-py/ai-ml-portfolio/tree/main/nyc-taxi-trip-duration"
GROUPS = {"Inside zone": "inside the charging zone", "Crosses boundary": "crossing the zone boundary", "Never touches zone": "never touching the zone"}

st.set_page_config(page_title="How long will my taxi take?", page_icon="🚕", layout="centered")


@st.cache_resource
def load_predictor() -> Predictor:
    return Predictor()


@st.cache_data
def load_routes() -> pd.DataFrame:
    d = pd.read_parquet(ASSETS / "routes.parquet")
    d["change"] = 100 * (d.m2025 / d.m2024 - 1)
    return d


def clock(hour: int) -> str:
    return f"{(hour % 12) or 12} {'am' if hour < 12 else 'pm'}"


def minutes(x: float) -> str:
    return f"{x:.0f} min"


P = load_predictor()
label = {i: f"{z.zone} ({z.borough})" for i, z in P.zones.iterrows()}
ordered = sorted(label, key=label.get)


def zone_picker(text: str, default: int, key: str, options=None) -> int:
    options = options if options is not None else ordered
    return st.selectbox(text, options, index=options.index(default) if default in options else 0, format_func=label.get, key=key)


st.title("How long will my taxi take?")
st.caption(f"New York Yellow Taxi trips, built from 90.7 million records. Based on 2023 and 2024 traffic, not live conditions. [How it works]({REPO})")
trip_tab, policy_tab = st.tabs(["Trip predictor", "Congestion pricing"])

with trip_tab:
    left, right = st.columns(2)
    with left:
        pu = zone_picker("Pickup", 186, "pu")
        day = DAYS.index(st.selectbox("Day", DAYS, index=2))
    with right:
        dz = zone_picker("Drop-off", 132, "dz")
        hour = st.select_slider("Pickup time", range(24), value=17, format_func=clock)
    holiday = st.checkbox("Public holiday")

    day_view = P.day_profile(pu, dz, day, holiday)
    now = day_view.iloc[hour]
    if not now.supported:
        st.warning("There isn't enough history to estimate this trip. Fewer than 20 taxi trips were recorded on this route in 2023, and too few between these boroughs at this time. Try another route or time.", icon="⚠️")
    else:
        a, b, c = st.columns(3)
        a.metric("Predicted trip time", minutes(now.minutes))
        b.metric("Likely range", f"{now.low:.0f} to {now.high:.0f} min", help="In tests, about 8 in 10 trips fell inside this range: 75% in autumn 2024 and 82% in early 2025.")
        c.metric("Usual time (lookup)", minutes(now.lookup), help="The middle 2023 trip time for this route and time of day, with no machine learning.")

        if now.past_trips >= 200:
            st.write(f"Based on **{now.past_trips:,.0f} trips** on this route in 2023.")
        elif now.past_trips >= 20:
            st.info(f"Only {now.past_trips:.0f} trips were recorded on this route in 2023, so treat this as a rough guide.", icon="ℹ️")
        else:
            found = {0: "No trips were", 1: "Only 1 trip was"}.get(int(now.past_trips), f"Only {now.past_trips:.0f} trips were")
            st.warning(f"{found} recorded on this route in 2023. The estimate borrows from similar routes and could be well off.", icon="⚠️")

        st.subheader("Best time to leave")
        waking = day_view[day_view.supported & day_view.hr.between(6, 22)]
        waking = waking if len(waking) else day_view[day_view.hr == hour]
        quick, slow = waking.loc[waking.minutes.idxmin()], waking.loc[waking.minutes.idxmax()]
        if slow.minutes - quick.minutes >= 2:
            st.write(f"Between 6 am and 10 pm, this trip is quickest around **{clock(int(quick.hr))}** ({minutes(quick.minutes)}) and slowest around **{clock(int(slow.hr))}** ({minutes(slow.minutes)}).")
        else:
            st.write("Between 6 am and 10 pm, the time of day makes little difference to this trip.")

        view = day_view[day_view.supported].assign(time=lambda d: d.hr.map(clock))
        x = alt.X("hr:Q", title="Pickup time", scale=alt.Scale(domain=[0, 23]), axis=alt.Axis(values=[0, 3, 6, 9, 12, 15, 18, 21], grid=False,
                  labelExpr="(datum.value % 12 == 0 ? 12 : datum.value % 12) + (datum.value < 12 ? ' am' : ' pm')"))
        lines = view.melt(["hr", "time"], ["minutes", "lookup"], "series", "value").replace({"minutes": "Model", "lookup": "Lookup"})
        band = alt.Chart(view).mark_area(color=BLUE, opacity=0.13).encode(x=x, y=alt.Y("low:Q", title="Minutes", scale=alt.Scale(zero=True)), y2="high:Q")
        colour = alt.Color("series:N", title=None, scale=alt.Scale(domain=["Model", "Lookup"], range=[BLUE, ORANGE]), legend=alt.Legend(orient="top"))
        curve = alt.layer(*[alt.Chart(lines[lines.series == name]).mark_line(strokeWidth=2, interpolate=shape).encode(x=x, y="value:Q", color=colour) for name, shape in (("Lookup", "step-after"), ("Model", "linear"))])
        rule = alt.Chart(view[view.hr == hour]).mark_rule(color=MUTED, strokeDash=[4, 4]).encode(x=x)
        dots = alt.Chart(view).mark_circle(color=BLUE, size=60).encode(x=x, y="minutes:Q", tooltip=[alt.Tooltip("time:N", title="Pickup"), alt.Tooltip("minutes:Q", title="Model (min)", format=".0f"),
               alt.Tooltip("lookup:Q", title="Lookup (min)", format=".0f"), alt.Tooltip("low:Q", title="Range from", format=".0f"), alt.Tooltip("high:Q", title="Range to", format=".0f")])
        st.altair_chart(band + curve + rule + dots, width="stretch")
        st.caption("Shaded area: likely range. Dashed line: your chosen time. The lookup moves in steps because it groups hours into six time bands.")

    with st.expander("How accurate is this?"):
        st.markdown(
            "- On 14 million trips from September to December 2024, the model was wrong by **4.33 minutes** on average. The lookup was wrong by 4.63, and a single citywide figure by 9.54.\n"
            "- Most of the accuracy comes from knowing the route. The model adds a reliable but modest gain.\n"
            "- It tends to predict **too short in autumn**, by about 2 minutes on average, because autumn 2024 was slower than usual.\n"
            "- It doesn't know about weather, events, roadworks or live traffic.")

with policy_tab:
    st.markdown("On **5 January 2025**, New York began charging vehicles to enter Manhattan at or below 60th Street. Pick a route to see how its trip time changed. Each year covers 6 January to 31 March.")
    R = load_routes()
    left, right = st.columns(2)
    with left:
        starts = [z for z in ordered if z in set(R.pu)]
        pu2 = zone_picker("Pickup", 186, "pu2", starts)
    with right:
        ends = [z for z in ordered if z in set(R.dz[R.pu == pu2])]
        dz2 = zone_picker("Drop-off", 132, "dz2", ends)
    r = R[(R.pu == pu2) & (R.dz == dz2)].iloc[0]
    peers = R[R.grp == r.grp].change
    lo, hi = np.percentile(peers, [10, 90])

    a, b, c = st.columns(3)
    a.metric("Early 2024", f"{r.m2024:.1f} min", help=f"{r.n2024:,} trips")
    b.metric("Early 2025", f"{r.m2025:.1f} min", help=f"{r.n2025:,} trips")
    c.metric("Change", f"{r.change:+.1f}%")
    st.write(f"This is a route **{GROUPS[r.grp]}**. Most routes like it changed by between {lo:+.0f}% and {hi:+.0f}%.")
    if min(r.n2024, r.n2025) < 500:
        st.info("This route has fewer than 500 trips in one of the years, so its change could easily be chance.", icon="ℹ️")

    bars = pd.DataFrame({"year": ["2023", "2024", "2025"], "minutes": [r.m2023, r.m2024, r.m2025], "trips": [r.n2023, r.n2024, r.n2025], "period": ["Before the charge", "Before the charge", "After the charge"]}).dropna()
    base = alt.Chart(bars).encode(y=alt.Y("year:N", title=None, scale=alt.Scale(paddingInner=0.3, paddingOuter=0.15)), x=alt.X("minutes:Q", title="Typical trip time (minutes)", axis=alt.Axis(grid=False)))
    st.altair_chart(base.mark_bar(cornerRadiusEnd=4).encode(color=alt.Color("period:N", title=None, scale=alt.Scale(domain=["Before the charge", "After the charge"], range=[GREY, BLUE]), legend=alt.Legend(orient="top")),
                    tooltip=["year", alt.Tooltip("minutes:Q", format=".1f"), alt.Tooltip("trips:Q", format=",")]) + base.mark_text(align="left", dx=6, color=MUTED).encode(text=alt.Text("minutes:Q", format=".1f")), width="stretch", height=210)

    st.subheader("The bigger picture")
    st.write("One route can change for many reasons. Across thousands of routes, a clearer pattern appears:")
    st.table(pd.DataFrame({"Routes": ["Inside the charging zone", "Crossing its boundary", "Never touching it", "Inside, relative to never touching"],
                           "2023 to 2024 (before)": ["+3.9%", "+3.5%", "+2.0%", "+1.9%"], "2024 to 2025 (after)": ["-2.2%", "-2.1%", "+1.5%", "-3.6%"]}).set_index("Routes"))
    st.write("Routes in the zone were getting slower than others, and that reversed after the charge began. This is **consistent with** the charge speeding up traffic, but it doesn't prove it. "
             "Weather and roadworks also differ between winters, and some traffic may have moved onto other routes.")

st.divider()
st.caption("Data: NYC Taxi and Limousine Commission. This is an independent project, not affiliated with the TLC or the City of New York.")
