# app.py — Olive Farm dashboard (Streamlit): live moisture, agent reports, Q&A chat
import json, uuid
import streamlit as st
import pandas as pd
import plotly.express as px
import base64
from confluent_kafka import Consumer


from agent_qa import build_agent
from semantic import PLOTS, classify

st.set_page_config(page_title="Olive Farm", page_icon="🫒", layout="wide")
def set_background(path):
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    st.markdown(f"""
    <style>
    .stApp {{
        background-image: linear-gradient(rgba(14,17,23,0.82), rgba(14,17,23,0.82)),
                          url("data:image/jpeg;base64,{b64}");
        background-size: cover;
        background-attachment: fixed;
    }}
    </style>""", unsafe_allow_html=True)

set_background("olive.jpg")

ICON = {"ok": "🟢", "dry": "🟠", "wet": "🔵", "sensor_fault": "🔴"}

# ---------- session state ----------
st.session_state.setdefault("status_feed", [])
st.session_state.setdefault("report_feed", [])
st.session_state.setdefault("chat_history", [])
if "qa_agent" not in st.session_state:
    st.session_state.qa_agent = build_agent()


# ---------- Kafka consumers (one per server process, replay from the start) ----------
@st.cache_resource
def get_consumer(topic: str):
    c = Consumer({"bootstrap.servers": "kafka:9092",
                  "group.id": f"streamlit-{topic}-{uuid.uuid4().hex[:8]}",
                  "auto.offset.reset": "earliest"})
    c.subscribe([topic])
    return c


def poll_into(topic: str, feed: list, max_n: int = 200):
    consumer = get_consumer(topic)
    for _ in range(max_n):
        msg = consumer.poll(0.05)
        if msg is None or msg.error():
            break
        feed.append(json.loads(msg.value()))
    del feed[:-1000]


# ---------- Tab 1: live moisture ----------
@st.fragment(run_every=3)
def live_panel():
    poll_into("plot-status", st.session_state.status_feed)
    feed = st.session_state.status_feed
    if not feed:
        st.info("Waiting for `plot-status` messages… is the Spark job running?")
        return
    df = pd.DataFrame(feed)
    df["window_start"] = pd.to_datetime(df["window_start"])
    df = (df.drop_duplicates(subset=["plot_id", "window_start"], keep="last")
            .sort_values("window_start"))
    df["state"] = df.apply(lambda r: classify(r.to_dict()), axis=1)

    latest = df.groupby("plot_id").tail(1).set_index("plot_id")
    for pid, row in latest.iterrows():
        if row["state"] != "ok":
            st.warning(f"{ICON[row['state']]} **{pid}** is **{row['state']}** "
                       f"(avg {row['avg_moisture']} %, min {row['min_moisture']} %)")

    cols = st.columns(len(PLOTS))
    for col, (pid, info) in zip(cols, PLOTS.items()):
        if pid in latest.index:
            r = latest.loc[pid]
            col.metric(f"{ICON[r['state']]} {pid} · {info['variety']}",
                       f"{r['avg_moisture']:.1f} %",
                       delta=f"{r['avg_moisture'] - info['moisture_min']:+.1f} vs min",
                       help=f"normal range {info['moisture_min']}–{info['moisture_max']} %")

    left, right = st.columns(2)
    fig = px.line(df, x="window_start", y="avg_moisture", color="plot_id", markers=True,
                  title="Average moisture per plot (%)")
    left.plotly_chart(fig, use_container_width=True)
    fig2 = px.line(df, x="window_start", y="min_moisture", color="plot_id", markers=True,
                   title="Minimum moisture per plot (%) — a sensor fault shows up here")
    right.plotly_chart(fig2, use_container_width=True)
    st.dataframe(df.tail(12).iloc[::-1], use_container_width=True, hide_index=True)


# ---------- Tab 2: agent reports ----------
@st.fragment(run_every=3)
def reports_panel():
    poll_into("agent-reports", st.session_state.report_feed)
    feed = st.session_state.report_feed
    if not feed:
        st.info("No report yet — the agent writes one when a plot changes state.")
        return
    df = (pd.DataFrame(feed).drop_duplicates(subset=["plot_id", "window_start"], keep="last")
            .sort_values("window_start", ascending=False))
    for _, r in df.head(20).iterrows():
        with st.expander(f"{ICON.get(r.get('state'), '⚪')} {r['plot_id']} · {r.get('state', '?')} · {r['window_start']}",
                         expanded=False):
            st.write(r["message"])
            st.success(f"**Recommendation:** {r['recommendation']}")


# ---------- Layout ----------
st.title("🫒 Olive grove · smart irrigation")
tab_live, tab_reports, tab_chat = st.tabs(["📊 Live moisture", "🚨 Agent reports", "💬 Ask the farm"])

with tab_live:
    live_panel()
with tab_reports:
    reports_panel()
with tab_chat:
    st.caption("Questions about the past, answered from the Parquet archive.")
    for role, content in st.session_state.chat_history:
        with st.chat_message(role):
            st.markdown(content)
    if q := st.chat_input("e.g. Which plot was the driest on 2026-07-01?"):
        st.session_state.chat_history.append(("user", q))
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Reading the archive…"):
                try:
                    result = st.session_state.qa_agent.invoke(
                        {"messages": [{"role": "user", "content": q}]})
                    answer = result["messages"][-1].content
                except Exception as e:
                    answer = f"Sorry, the agent failed: {e}"
            st.markdown(answer)
        st.session_state.chat_history.append(("assistant", answer))