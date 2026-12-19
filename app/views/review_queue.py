"""Review queue + automation monitor."""
from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st

from app.views.common import banner, service_or_stop
from rentwise import config, fraud


def _queue_tab(svc):
    store = svc.store
    key = st.text_input("Reviewer access key", type="password", key="review_access_key")
    authorized = config.admin_authorized(key)
    if not svc.model.is_demo and not authorized:
        st.info("Authorized reviewers only. Enter the configured access key.")
        return
    q = store.queue("pending", 500)
    c1, c2, c3 = st.columns(3)
    c1.metric("Pending review", len(q))
    done = store.queue(None, 2000)
    done = done[done.status != "pending"]
    c2.metric("Resolved", len(done))
    c3.metric("Confirmed fraud", int((done.status == "confirmed_fraud").sum()))
    st.caption(f"Listings with a risk score ≥ {config.REVIEW_RISK_THRESHOLD} enter the queue automatically "
               "after every weekly run. Confirmed-fraud decisions are excluded from future model retraining.")
    if q.empty:
        st.success("The queue is empty.")
        return

    view = q[["id", "risk_score", "reason", "price", "fair_price", "z_score", "floor_area", "district_id"]].copy()
    view["district_id"] = view["district_id"].map(lambda d: svc.onto.district_name(d) or d)
    sel = st.dataframe(view.round(1), hide_index=True, width="stretch", on_select="rerun",
                       selection_mode="single-row", key="queue_table")
    rows = sel.selection.rows if sel and sel.selection else []
    item = q.iloc[rows[0]] if rows else q.iloc[0]
    st.subheader(f"Queue item #{item['id']}  ·  listing {item['listing_id']}")
    rec = store.get_listing(item["listing_id"]) or {}
    a, b = st.columns([1, 1])
    with a:
        st.metric("Asking price", f"{item['price']:,.0f} AMD",
                  f"{(item['price'] / item['fair_price'] - 1) * 100:+.0f} % vs fair" if item["fair_price"] else None,
                  delta_color="off")
        st.write(f"**Risk {item['risk_score']:.0f}/100** - z = {item['z_score']:+.2f}")
        for code in (item["reason"] or "").split("; "):
            if code:
                st.markdown(f"- **{code}** - {fraud.FLAG_INFO.get(code, '')}")
        if rec.get("description"):
            st.info(rec["description"])
    with b:
        hist = store.price_history(item["listing_id"])
        if len(hist) > 1:
            st.plotly_chart(px.line(hist, x="seen_at", y="price", markers=True, title="Price history"),
                            use_container_width=True)
        else:
            st.caption("Single price observation (no price changes recorded).")
        if rec.get("url"):
            st.link_button("Open original ad", rec["url"])

    if not authorized:
        st.info("Read-only preview. Configure RENTWISE_API_KEY and enter it to resolve items.")
        return
    with st.form("resolve"):
        reviewer = st.text_input("Reviewer", "reviewer")
        note = st.text_input("Note (optional)")
        c1, c2, c3 = st.columns(3)
        decision = None
        if c1.form_submit_button("Confirm fraud", type="primary", width="stretch"):
            decision = "confirmed_fraud"
        if c2.form_submit_button("Legitimate", width="stretch"):
            decision = "legit"
        if c3.form_submit_button("Dismiss", width="stretch"):
            decision = "dismissed"
        if decision:
            store.resolve_review(int(item["id"]), decision, reviewer, note or None)
            st.rerun()


def _automation_tab(svc):
    store = svc.store
    counts = store.counts()
    st.subheader("Inventory lifecycle")
    c = pd.DataFrame({"status": list(counts["by_status"]), "listings": list(counts["by_status"].values())})
    a, b = st.columns([1, 2])
    a.dataframe(c, hide_index=True, width="stretch")
    b.markdown(f"""
| Step | Rule |
|---|---|
| **Harvest** | weekly cron (Mon 03:00) - robots.txt respected, rate-limited |
| **Obsolete** | not seen for **{config.STALE_AFTER_DAYS} days** → `expired` |
| **Purge** | expired for **{config.PURGE_AFTER_DAYS} days** → deleted (unless awaiting review) |
| **Outliers** | risk ≥ **{config.REVIEW_RISK_THRESHOLD}** → review queue |
""")
    st.subheader("Run history")
    runs = store.job_runs(30)
    if runs.empty:
        st.info("No runs recorded yet.")
        return
    runs["stats"] = runs["stats"].map(lambda s: json.loads(s) if s else {})
    flat = pd.DataFrame({
        "run": runs["id"], "job": runs["job"], "started": runs["started_at"], "status": runs["status"],
        "new": runs["stats"].map(lambda s: s.get("harvest", {}).get("new")),
        "expired": runs["stats"].map(lambda s: s.get("expire", {}).get("expired")),
        "purged": runs["stats"].map(lambda s: s.get("expire", {}).get("purged")),
        "scored": runs["stats"].map(lambda s: s.get("scored")),
        "queued": runs["stats"].map(lambda s: s.get("review", {}).get("queued")),
        "sec": runs["stats"].map(lambda s: s.get("seconds")),
    })
    st.dataframe(flat, hide_index=True, width="stretch")
    ok = flat.dropna(subset=["new"]).sort_values("run")
    if len(ok) > 1:
        fig = px.bar(ok.melt(id_vars="started", value_vars=["new", "expired", "purged", "queued"]),
                     x="started", y="value", color="variable", barmode="group",
                     labels={"value": "listings", "started": "", "variable": ""})
        fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.15))
        st.plotly_chart(fig, use_container_width=True)


def render():
    svc = service_or_stop()
    st.title("Review Queue & Automation")
    banner(svc)
    t1, t2 = st.tabs(["Review queue", "Weekly automation"])
    with t1:
        _queue_tab(svc)
    with t2:
        _automation_tab(svc)
