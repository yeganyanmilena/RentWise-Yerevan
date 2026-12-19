"""Ontology explorer: tier map, point reasoning, SPARQL console, Turtle schema."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.views.common import MAP_STYLE, TIER_COLORS, banner, service_or_stop
from rentwise import config

SAMPLES = {
    "All metro stations": "SELECT ?station ?lat ?lon WHERE {\n  ?s a rw:MetroStation ; rdfs:label ?station ;\n     geo:lat ?lat ; geo:long ?lon .\n} ORDER BY ?station",
    "Universities": "SELECT ?name WHERE { ?u a rw:University ; rdfs:label ?name } ORDER BY ?name",
    "Rule thresholds stored in the ontology": "SELECT ?class ?max_km WHERE {\n  ?c rw:maxDistanceKm ?max_km ; rdfs:label ?class .\n}",
    "Value tiers and ranks": "SELECT ?tier ?rank ?definition WHERE {\n  ?t a rw:ValueTier ; rdfs:label ?tier ; rw:tierRank ?rank ; rdfs:comment ?definition .\n} ORDER BY DESC(?rank)",
    "Districts": "SELECT ?district WHERE { ?d a rw:District ; rdfs:label ?district } ORDER BY ?district",
}


@st.cache_data(show_spinner="Classifying the city grid with the ontology rules...")
def tier_grid(_onto, precision: str, n: int = 55) -> pd.DataFrame:
    lat = np.linspace(40.08, 40.25, n)
    lon = np.linspace(44.42, 44.63, n)
    g = pd.DataFrame([(a, b) for a in lat for b in lon], columns=["lat", "lon"])
    pf = _onto.proximity_frame(g.lat, g.lon)
    g["tier"] = pf["tier"].to_numpy()
    g["dist_centre_km"] = pf["dist_centre_km"].to_numpy()
    return g[g.dist_centre_km <= 12].reset_index(drop=True)


def render():
    svc = service_or_stop()
    onto = svc.onto
    st.title("Ontology Explorer")
    st.write("The knowledge-engineering layer: an OWL/RDF ontology of Yerevan (districts, metro stations, "
             "universities, the city centre) plus SPARQL rules that place any coordinate in a "
             "**baseline value tier** from its geographic proximities.")
    banner(svc)
    t1, t2, t3, t4 = st.tabs(["Tier map", "Explain a point", "SPARQL console", "Schema (Turtle)"])

    with t1:
        th = onto.thresholds
        st.caption(f"Rules: Central ≤ {th['CentralLocation']:g} km from the centre · Metro-accessible ≤ "
                   f"{th['MetroAccessible']:g} km · University hub ≤ {th['UniversityHub']:g} km. "
                   "Premium = Central ∧ Metro; High = any one of the three; Standard = inner city; else Peripheral.")
        g = tier_grid(onto, onto.precision)
        fig = px.scatter_map(g, lat="lat", lon="lon", color="tier", color_discrete_map=TIER_COLORS,
                             category_orders={"tier": ["Premium", "High", "Standard", "Peripheral"]},
                             opacity=0.5, zoom=10.8, map_style=MAP_STYLE, center={"lat": 40.175, "lon": 44.52})
        fig.update_traces(marker=dict(size=11))
        pts = onto.poi_frame()
        for kind, color in (("metro", "#111827"), ("university", "#059669"), ("centre", "#F59E0B")):
            d = pts[pts.kind == kind]
            fig.add_trace(go.Scattermap(lat=d.lat, lon=d.lon, mode="markers", name=kind, text=d.name,
                                        hoverinfo="text", marker=dict(size=9, color=color)))
        fig.update_layout(height=520, margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h", y=1.03))
        st.plotly_chart(fig, use_container_width=True)
        share = g.tier.value_counts(normalize=True).mul(100).round(1)
        st.write("Share of the mapped city area: " + " · ".join(f"**{k}** {v}%" for k, v in share.items()))

    with t2:
        c1, c2 = st.columns(2)
        lat = c1.number_input("Latitude", 40.0, 40.4, 40.1850, 0.001, format="%.5f", key="onto_lat")
        lon = c2.number_input("Longitude", 44.3, 44.8, 44.5110, 0.001, format="%.5f", key="onto_lon")
        a = onto.assess(lat, lon)
        m1, m2, m3 = st.columns(3)
        m1.metric("Tier", a.tier)
        m2.metric("District", a.district or "outside Yerevan")
        m3.metric("Inferred classes", ", ".join(a.flags) or "none")
        for line in a.explanation:
            st.write("•", line)
        st.caption("This reasoning runs as SPARQL CONSTRUCT rules over the RDF graph; a unit test checks "
                   "that the fast NumPy implementation used for bulk scoring gives identical tiers.")

    with t3:
        choice = st.selectbox("Sample query", list(SAMPLES))
        query = st.text_area("SPARQL (prefixes rw:, rdfs:, geo:, xsd: are predefined)", SAMPLES[choice], height=150,
                             key=f"sparql_{choice}")
        if st.button("Run query", type="primary"):
            try:
                df = onto.sparql(query)
                st.dataframe(df.head(500), hide_index=True, width="stretch")
                st.caption(f"{len(df)} row(s)")
            except Exception as exc:                          # noqa: BLE001
                st.error(f"Query error: {exc}")

    with t4:
        st.download_button("Download full knowledge base (Turtle)", onto.to_turtle(), "yerevan_kb.ttl",
                           "text/turtle")
        st.code(config.TBOX_PATH.read_text(encoding="utf-8"), language="turtle")
