"""Fair-Price Check: coordinates -> fair price, standard deviations, verdict, fraud flags."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.views.common import CENTER, MAP_STYLE, TIER_COLORS, VERDICT_TEXT, banner, service_or_stop

RENOVATIONS = ["euro renovation", "designer renovation", "cosmetic renovation", "major renovation",
               "partial renovation", "no renovation"]


@st.cache_data(show_spinner="Computing fair-price surface...")
def price_surface(_svc, model_stamp: str, area: float = 65.0, n: int = 34) -> pd.DataFrame:
    lat = np.linspace(40.10, 40.24, n)
    lon = np.linspace(44.44, 44.62, n)
    g = pd.DataFrame([(a, b) for a in lat for b in lon], columns=["lat", "lon"])
    g["floor_area"] = area
    g = g[_svc.onto.proximity_frame(g.lat, g.lon)["dist_centre_km"].to_numpy() <= 11].reset_index(drop=True)
    p = _svc.model.predict(g, _svc.onto)
    g["ppm2"] = p["fair_price"].to_numpy() / area
    return g


def _bell(fair: float, sigma: float, advertised: float | None) -> go.Figure:
    lo, hi = math.exp(math.log(fair) - 4 * sigma), math.exp(math.log(fair) + 4 * sigma)
    x = np.linspace(lo, hi, 400)
    pdf = np.exp(-0.5 * ((np.log(x) - math.log(fair)) / sigma) ** 2) / (x * sigma * math.sqrt(2 * math.pi))
    fig = go.Figure()
    for k, col in ((2, "rgba(148,163,184,.25)"), (1, "rgba(37,99,235,.28)")):
        m = (np.log(x) >= math.log(fair) - k * sigma) & (np.log(x) <= math.log(fair) + k * sigma)
        fig.add_trace(go.Scatter(x=x[m], y=pdf[m], fill="tozeroy", mode="none", fillcolor=col,
                                 name=f"±{k}σ", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=pdf, mode="lines", line=dict(color="#1E3A8A", width=2),
                             name="plausible rents", hoverinfo="skip"))
    fig.add_vline(x=fair, line_dash="dot", line_color="#1E3A8A", annotation_text="fair value")
    if advertised:
        fig.add_vline(x=advertised, line_color="#DC2626", line_width=3,
                      annotation_text="advertised", annotation_position="top")
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), yaxis_visible=False,
                      xaxis_title="Monthly rent (AMD)", legend=dict(orientation="h", y=1.12))
    return fig


def _map(svc, lat: float, lon: float, surface: bool, stamp: str) -> go.Figure:
    pts = svc.onto.poi_frame()
    fig = go.Figure()
    if surface:
        s = price_surface(svc, stamp)
        fig = px.scatter_map(s, lat="lat", lon="lon", color="ppm2", opacity=0.45, size_max=12,
                             color_continuous_scale="Viridis", zoom=11, map_style=MAP_STYLE,
                             labels={"ppm2": "AMD/m² (65 m² flat)"}, center=CENTER)
        fig.update_traces(marker=dict(size=13))
    for kind, color, sym in (("metro", "#7C3AED", "rail"), ("university", "#059669", "college"),
                             ("centre", "#F59E0B", "star")):
        d = pts[pts.kind == kind]
        fig.add_trace(go.Scattermap(lat=d.lat, lon=d.lon, mode="markers", name=kind,
                                    marker=dict(size=10, color=color), text=d.name, hoverinfo="text"))
    fig.add_trace(go.Scattermap(lat=[lat], lon=[lon], mode="markers", name="your property",
                                marker=dict(size=18, color="#DC2626"), hoverinfo="name"))
    fig.update_layout(map=dict(style=MAP_STYLE, center={"lat": lat, "lon": lon}, zoom=12.3),
                      height=470, margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h", y=1.02))
    return fig


def render():
    svc = service_or_stop()
    pts = svc.onto.poi_frame()
    st.title("Fair-Price Check")
    st.write("Enter **coordinates** and the apartment's characteristics. The engine combines the "
             "municipal real-estate ontology, a geo-aware ML model and the available inventory to estimate what the "
             "rent should be, **how many standard deviations** an advertised price is away from it, and "
             "whether the ad shows predatory-pricing or fraud traits.")
    banner(svc)

    presets = {"Custom coordinates": None}
    for r in pts.itertuples():
        presets[{"metro": "Metro", "university": "University", "centre": "Centre"}[r.kind] + f" · {r.name}"] = (r.lat, r.lon)
    st.session_state.setdefault("lat", 40.18500)
    st.session_state.setdefault("lon", 44.51100)

    def apply_preset():
        p = presets[st.session_state["preset"]]
        if p:
            st.session_state["lat"], st.session_state["lon"] = p

    c0, c1, c2 = st.columns([2, 1, 1])
    c0.selectbox("Start from a landmark", list(presets), key="preset", on_change=apply_preset)
    c1.number_input("Latitude", 40.0, 40.4, step=0.001, format="%.5f", key="lat")
    c2.number_input("Longitude", 44.3, 44.8, step=0.001, format="%.5f", key="lon")
    lat, lon = st.session_state["lat"], st.session_state["lon"]

    with st.form("assess"):
        a, b, c = st.columns(3)
        area = a.number_input("Floor area (m²)", 13.0, 500.0, 65.0, 1.0)
        rooms = a.number_input("Rooms", 1, 8, 2)
        reno = a.selectbox("Renovation", RENOVATIONS)
        floor = b.number_input("Floor", 1, 40, 4)
        floors = b.number_input("Floors in building", 1, 40, 9)
        elevator = b.selectbox("Elevator", ["Yes", "No"])
        furniture = c.selectbox("Furniture", ["available", "partial", "not available"])
        construction = c.selectbox("Construction", ["stone", "monolith", "panel", "other"])
        price = c.number_input("Advertised rent (AMD, 0 = skip)", 0, 20_000_000, 0, 10_000)
        desc = st.text_area("Ad text (optional) - scanned for scam language (EN / RU / HY)", height=70)
        contact = st.text_input("Contact id / phone hash (optional)")
        go_btn = st.form_submit_button("Assess", type="primary", width="stretch")

    if not go_btn:
        st.session_state.setdefault("surface", True)
    show_surface = st.toggle("Show the fair-price surface (65 m² reference flat)", key="surface")

    if go_btn:
        if floor > floors:
            st.error("Apartment floor cannot exceed the total number of floors.")
            st.stop()
        attrs = dict(number_of_rooms=int(rooms), renovation=reno, floor=int(floor),
                     floors_in_the_building=int(floors), elevator=int(elevator == "Yes"),
                     furniture=furniture, construction_type=construction)
        loc = svc.onto.assess(lat, lon, use_sparql=False)
        if not loc.in_yerevan:
            st.error(f"These coordinates are {loc.dist_centre_km:.0f} km from the centre of Yerevan.")
            st.stop()
        res = svc.assess(lat, lon, area, price, attrs, desc or None, contact or None) if price > 0 \
            else svc.valuation(lat, lon, area, attrs)
        st.session_state["last_result"] = res

    res = st.session_state.get("last_result")
    if res:
        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Fair monthly rent", f"{res['fair_price_amd']:,} AMD")
        m2.metric("Approx. rent spread (σ)", f"±{res['std_dev_amd']:,} AMD", f"{res['std_dev_log']*100:.1f}% (log σ)",
                  delta_color="off")
        m3.metric("90 % interval", f"{res['interval_90']['low']:,} – {res['interval_90']['high']:,}")
        loc = res["location"]
        m4.metric("Ontology tier", loc["tier"], f"{loc['district'] or '—'}", delta_color="off")

        if "verdict" in res:
            label, kind = VERDICT_TEXT[res["verdict"]]
            getattr(st, kind)(f"**{label}** - advertised {res['advertised_price_amd']:,} AMD is "
                              f"**{res['z_score']:+.2f} σ** from fair value "
                              f"({res['difference_pct']:+.1f} %, percentile {res['percentile']:.0f}).")
            risk = res["risk"]
            r1, r2 = st.columns([1, 3])
            r1.metric("Fraud / predatory risk", f"{risk['score']:.0f} / 100", risk["level"].upper(),
                      delta_color="off")
            with r2:
                if risk["flags"]:
                    for f in risk["flags"]:
                        st.markdown(f"- **{f['code']}** - {f['meaning']}")
                else:
                    st.success("No fraud or predatory-pricing traits detected.")
        st.plotly_chart(_bell(res["fair_price_amd"], res["std_dev_log"], res.get("advertised_price_amd")),
                        use_container_width=True)

        lm = res["local_market"]
        if lm.get("n"):
            st.caption(f"Live neighbourhood: {lm['n']} active ads within {lm['radius_km']} km - median "
                       f"{lm['median_ppm2']:,.0f} AMD/m² (IQR {lm['p25_ppm2']:,.0f}–{lm['p75_ppm2']:,.0f}). "
                       f"Model fair price: {res['price_per_m2_amd']:,} AMD/m².")
        with st.expander("Why this tier? (ontology reasoning)"):
            for line in loc["explanation"]:
                st.write("•", line)
        st.caption(f"Model geo-resolution: **{res['model']['geo_resolution']}** · "
                   f"trained on: {res['model']['trained_on']}")

    stamp = svc.model.metrics.get("trained_at", "")
    st.plotly_chart(_map(svc, lat, lon, show_surface, stamp), use_container_width=True)
