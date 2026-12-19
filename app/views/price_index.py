"""Neighbourhood price indexes (live, from the weekly snapshots)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app import views
from app.views.common import MAP_STYLE, TIER_COLORS, banner, service_or_stop
from rentwise import index as index_mod


def render():
    svc = service_or_stop()
    st.title("Neighbourhood Price Index")
    st.write("Recomputed after every weekly harvest from the **active** listings. Listings flagged as "
             "high-risk by the fraud engine are excluded, to reduce the influence of suspicious ads.")
    banner(svc)

    hist = svc.store.snapshots()
    if hist.empty:
        st.info("No snapshots yet - run `python -m rentwise.jobs weekly` (or `bootstrap-demo`).")
        return
    hist = index_mod.with_changes(hist)

    city = hist[hist.scope == "city"].sort_values("snapshot_date")
    if len(city):
        last = city.iloc[-1]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("City median", "—" if pd.isna(last.median_ppm2) else f"{last.median_ppm2:,.0f} AMD/m²",
                  None if pd.isna(last.ppm2_wow_pct) else f"{last.ppm2_wow_pct:+.1f} % w/w", delta_color="off")
        c2.metric("Quality-adjusted index", "—" if pd.isna(last.qa_index) else f"{last.qa_index:.1f}",
                  None if pd.isna(last.qa_wow_pct) else f"{last.qa_wow_pct:+.1f} % w/w", delta_color="off")
        c3.metric("Active listings (clean)", f"{int(last.n_active):,}")
        c4.metric("Snapshots", f"{city.snapshot_date.nunique()}")

    scope = st.radio("Scope", ["district", "tier", "city"], horizontal=True)
    metric = st.radio("Measure", ["qa_index", "median_ppm2"], horizontal=True,
                      format_func=lambda m: {"qa_index": "Quality-adjusted index (100 = fair value)",
                                             "median_ppm2": "Median price per m² (AMD)"}[m])
    sub = hist[hist.scope == scope]
    ids = sorted(sub.scope_id.unique())
    default = ids if scope != "district" else sub.groupby("scope_id").n_active.mean().nlargest(5).index.tolist()
    pick = st.multiselect("Show", ids, default=default,
                          format_func=lambda i: svc.onto.district_name(i) or i)
    plot = sub[sub.scope_id.isin(pick)].dropna(subset=[metric]).copy()
    plot["name"] = plot.scope_id.map(lambda i: svc.onto.district_name(i) or i)
    if plot.empty:
        st.info("Not enough listings per group yet (minimum 8).")
    else:
        fig = px.line(plot, x="snapshot_date", y=metric, color="name", markers=True,
                      color_discrete_map=TIER_COLORS if scope == "tier" else None,
                      labels={"snapshot_date": "Snapshot", metric: "", "name": ""})
        if metric == "qa_index":
            fig.add_hline(y=100, line_dash="dot", line_color="#64748B")
        fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Latest snapshot by district")
    latest = hist[(hist.scope == "district") & (hist.snapshot_date == hist.snapshot_date.max())].copy()
    if latest.empty:
        st.info("No district-level observations with identified locations.")
        return
    latest["district"] = latest.scope_id.map(svc.onto.district_name)
    latest[["lat", "lon"]] = latest.scope_id.map(svc.onto.district_centroid).apply(pd.Series)
    cols = ["district", "n_active", "median_ppm2", "qa_index", "ppm2_wow_pct", "ppm2_4w_pct"]
    st.dataframe(latest[cols].sort_values("median_ppm2", ascending=False).round(1), hide_index=True,
                 width="stretch")
    ok = latest.dropna(subset=["median_ppm2"])
    if len(ok):
        fig = px.scatter_map(ok, lat="lat", lon="lon", size="n_active", color="median_ppm2", text="district",
                             color_continuous_scale="Viridis", zoom=10.6, map_style=MAP_STYLE,
                             labels={"median_ppm2": "AMD/m²"})
        fig.update_layout(height=430, margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("How the index is built"):
        st.markdown("""
- **Median price per m²** per scope, with quartiles and MAD, from all clean active listings.
- **Quality-adjusted index** = 100 · exp(median of log(advertised / model fair price)). It compares each ad with
  the fair price of *that very apartment*, so a week with more large or luxury flats does not fake a price rise
  (same idea as a hedonic index). 100 means asking prices equal modelled fair value.
- Groups with fewer than 8 ads are not published. Snapshots are stored permanently, so history survives the
  purge of old listings.
""")
