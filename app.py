import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import networkx as nx
import time

# ─────────────────────────────────────────
# PAGE CONFIG & THEME
# ─────────────────────────────────────────
st.set_page_config(
    page_title="ScanPort-OPS | Digital Twin",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS — dark maritime theme
st.markdown("""
<style>
  /* Background & base */
  [data-testid="stAppViewContainer"] { background: #0b1120; }
  [data-testid="stSidebar"] { background: #0d1626; border-right: 1px solid #1e3050; }
  .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

  /* Typography */
  html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; color: #c8d8f0; }
  h1, h2, h3 { color: #e8f0fe; letter-spacing: -0.02em; }

  /* Metric cards */
  [data-testid="metric-container"] {
    background: #111d33;
    border: 1px solid #1e3050;
    border-radius: 10px;
    padding: 1rem 1.25rem;
  }
  [data-testid="stMetricValue"] { font-size: 1.8rem !important; font-weight: 700; color: #4fc3f7; }
  [data-testid="stMetricLabel"] { color: #7b96b8 !important; font-size: 0.75rem !important; text-transform: uppercase; letter-spacing: 0.06em; }

  /* Sidebar nav */
  .stRadio label { font-size: 0.88rem; color: #8aa8cc; }
  .stRadio [data-testid="stMarkdownContainer"] p { margin: 0; }

  /* Section headers */
  .section-tag {
    display: inline-block;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #4fc3f7;
    background: #0d2540;
    border: 1px solid #1e4a7a;
    padding: 2px 8px;
    border-radius: 4px;
    margin-bottom: 6px;
  }

  /* Zone cluster badge */
  .badge-ok { background: #0d2a1a; color: #4caf82; border: 1px solid #1a5535; padding: 2px 8px; border-radius: 12px; font-size: 0.72rem; }
  .badge-warn { background: #2a1a0d; color: #f59e0b; border: 1px solid #7c4a0d; padding: 2px 8px; border-radius: 12px; font-size: 0.72rem; }
  .badge-crit { background: #2a0d0d; color: #f87171; border: 1px solid #7c1a1a; padding: 2px 8px; border-radius: 12px; font-size: 0.72rem; }

  /* Hide Streamlit watermark */
  #MainMenu, footer { visibility: hidden; }
  [data-testid="stDecoration"] { display: none; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# SHARED PLOT LAYOUT
# ─────────────────────────────────────────
PLOT_BG = "#0b1120"
PAPER_BG = "#0b1120"
GRID_COLOR = "#1a2d4a"
FONT_COLOR = "#c8d8f0"

def themed_layout(fig, title="", height=420):
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=FONT_COLOR)),
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(color=FONT_COLOR, size=12),
        height=height,
        margin=dict(l=40, r=20, t=50 if title else 20, b=40),
        xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
    )
    return fig

# ─────────────────────────────────────────
# DATA LOADING  (cached)
# ─────────────────────────────────────────
@st.cache_data(show_spinner="Loading event data…")
def load_events():
    df = pd.read_csv("data/raw/scanport_noisy_events_cleaned.csv", parse_dates=["timestamp"])
    return df

@st.cache_data(show_spinner="Loading occupancy data…")
def load_occupancy():
    est = pd.read_csv("data/processed/estimated_occupancy.csv", parse_dates=["timestamp"])
    merged = pd.read_csv("data/processed/merged_occupancy.csv", parse_dates=["timestamp"])
    return est, merged

@st.cache_data(show_spinner="Loading evaluation metrics…")
def load_metrics():
    gm = pd.read_csv("evaluation/global_metrics_v3.csv")
    zm = pd.read_csv("evaluation/zone_metrics_v3.csv")
    return gm, zm

@st.cache_data(show_spinner="Loading anomaly labels…")
def load_anomalies():
    return pd.read_csv("data/anomaly_labels.csv")

events = load_events()
est_occ, merged = load_occupancy()
global_m, zone_m = load_metrics()
anomaly_labels = load_anomalies()

zones = sorted(events["zone_id"].dropna().unique())

# ─────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏗️ ScanPort-OPS")
    st.markdown("<span style='color:#7b96b8; font-size:0.78rem;'>Digital Twin Benchmark v1.0</span>", unsafe_allow_html=True)
    st.divider()

    page = st.radio(
        "Navigate",
        ["📊 Overview", "🗺️ Port Map", "📈 Occupancy Analysis",
         "🚨 Anomaly Detection", "🔀 Cargo Flow Network",
         "🎬 Live Simulation", "🎮 Manual Control", "🏆 Model Evaluation"],
        label_visibility="collapsed"
    )

    st.divider()

    # Quick global stats in sidebar
    st.markdown("<div class='section-tag'>Live Stats</div>", unsafe_allow_html=True)
    anomaly_rate = events["anomaly_flag"].mean() * 100
    noise_rate = events["noise_flag"].mean() * 100
    st.caption(f"⚠️ Anomaly rate: **{anomaly_rate:.1f}%**")
    st.caption(f"📡 Noise rate: **{noise_rate:.1f}%**")
    st.caption(f"🗓️ Period: Jan–Feb 2026")

# ─────────────────────────────────────────
# OVERVIEW
# ─────────────────────────────────────────
if page == "📊 Overview":
    st.markdown("## Smart Port Logistics — Digital Twin Dashboard")
    st.markdown("<span style='color:#7b96b8;'>Event-sourced zone occupancy benchmark with scan noise and operational anomalies</span>", unsafe_allow_html=True)
    st.markdown("---")

    # KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Cargo Units", f"{events['cargo_id'].nunique():,}")
    c2.metric("Total Events", f"{len(events):,}")
    c3.metric("Zones", len(zones))
    c4.metric("Anomalies", f"{int(events['anomaly_flag'].sum()):,}")
    c5.metric("Noise Events", f"{int(events['noise_flag'].sum()):,}")

    st.markdown("---")
    left, right = st.columns([1.2, 1])

    # Activity distribution
    with left:
        st.markdown("<div class='section-tag'>Activity Breakdown</div>", unsafe_allow_html=True)
        act = events["activity"].value_counts().reset_index()
        act.columns = ["activity", "count"]
        colors = ["#4fc3f7", "#0288d1", "#0097a7", "#26c6da", "#80deea", "#b2ebf2"]
        fig = go.Figure(go.Bar(
            x=act["activity"], y=act["count"],
            marker_color=colors[:len(act)],
            text=act["count"].apply(lambda x: f"{x:,}"),
            textposition="outside", textfont=dict(color=FONT_COLOR, size=11)
        ))
        themed_layout(fig, height=320)
        fig.update_layout(xaxis_title="Activity", yaxis_title="Event Count")
        st.plotly_chart(fig, use_container_width=True)

    # Cargo type mix
    with right:
        st.markdown("<div class='section-tag'>Cargo Type Mix</div>", unsafe_allow_html=True)
        ct = events["cargo_type"].value_counts()
        fig2 = go.Figure(go.Pie(
            labels=ct.index, values=ct.values,
            hole=0.55,
            marker=dict(colors=["#4fc3f7", "#f59e0b", "#f87171", "#4caf82"]),
            textfont=dict(color=FONT_COLOR)
        ))
        fig2.update_traces(textposition="outside")
        themed_layout(fig2, height=320)
        fig2.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.1))
        st.plotly_chart(fig2, use_container_width=True)

    # Hourly event rhythm
    st.markdown("<div class='section-tag'>Hourly Event Rhythm</div>", unsafe_allow_html=True)
    events["hour"] = events["timestamp"].dt.hour
    hourly = events.groupby(["hour", "cargo_type"]).size().reset_index(name="count")
    fig3 = px.area(
        hourly, x="hour", y="count", color="cargo_type",
        color_discrete_sequence=["#4fc3f7", "#f59e0b", "#f87171", "#4caf82"],
    )
    themed_layout(fig3, height=260)
    fig3.update_layout(xaxis_title="Hour of Day", yaxis_title="Event Count",
                       legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig3, use_container_width=True)


# ─────────────────────────────────────────
# PORT MAP
# ─────────────────────────────────────────
elif page == "🗺️ Port Map":
    st.markdown("## Warehouse Zone Layout")
    st.markdown("<span style='color:#7b96b8;'>Colour = mean estimated occupancy. Click a zone for details.</span>", unsafe_allow_html=True)

    zone_avg = est_occ.groupby("zone")["estimated_occupancy"].mean()
    zone_max = zone_avg.max()

    # Build heatmap grid
    cols_n = 5
    zone_list = sorted(zone_avg.index)
    rows_n = int(np.ceil(len(zone_list) / cols_n))

    grid_z, grid_text, grid_custom = [], [], []
    for r in range(rows_n):
        row_z, row_t, row_c = [], [], []
        for c in range(cols_n):
            idx = r * cols_n + c
            if idx < len(zone_list):
                z = zone_list[idx]
                val = zone_avg.get(z, 0)
                row_z.append(val)
                row_t.append(z)
                row_c.append(f"{z}<br>Avg occ: {val:.0f}")
            else:
                row_z.append(None)
                row_t.append("")
                row_c.append("")
        grid_z.append(row_z)
        grid_text.append(row_t)
        grid_custom.append(row_c)

    fig = go.Figure(go.Heatmap(
        z=grid_z,
        text=grid_text,
        customdata=grid_custom,
        texttemplate="%{text}",
        textfont=dict(size=13, color="white"),
        colorscale=[[0, "#0d2540"], [0.4, "#1565c0"], [0.75, "#f59e0b"], [1.0, "#f87171"]],
        showscale=True,
        colorbar=dict(title="Avg Occupancy", tickfont=dict(color=FONT_COLOR)),
        hovertemplate="%{customdata}<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG,
        height=420, font=dict(color=FONT_COLOR),
        xaxis=dict(showticklabels=False, showgrid=False),
        yaxis=dict(showticklabels=False, showgrid=False),
        margin=dict(l=10, r=10, t=20, b=10),
        annotations=[
            dict(x=2, y=-0.2, text="🚛 Dispatch Gate", showarrow=False, font=dict(color="#7b96b8")),
            dict(x=-0.15, y=rows_n/2, text="🚢 Dock", showarrow=False, textangle=-90, font=dict(color="#7b96b8")),
        ]
    )
    st.plotly_chart(fig, use_container_width=True)

    # Zone detail selector
    st.markdown("---")
    sel_zone = st.selectbox("Select zone to inspect", zone_list)
    z_data = merged[merged["zone"] == sel_zone].sort_values("timestamp")

    c1, c2, c3 = st.columns(3)
    c1.metric("Avg True Occ.", f"{z_data['true_occupancy'].mean():.0f}")
    c2.metric("Avg Est. Occ.", f"{z_data['estimated_occupancy'].mean():.0f}")
    zm_row = zone_m[zone_m["zone"] == sel_zone]
    if not zm_row.empty:
        c3.metric("Zone R²", f"{zm_row['R2'].values[0]:.3f}")

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=z_data["timestamp"], y=z_data["true_occupancy"],
                              name="Ground Truth", line=dict(color="#4caf82", width=1.5)))
    fig2.add_trace(go.Scatter(x=z_data["timestamp"], y=z_data["estimated_occupancy"],
                              name="Estimated", line=dict(color="#4fc3f7", width=1.5, dash="dot")))
    themed_layout(fig2, title=f"Zone {sel_zone} — Occupancy Over Time", height=300)
    fig2.update_layout(legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig2, use_container_width=True)


# ─────────────────────────────────────────
# OCCUPANCY ANALYSIS
# ─────────────────────────────────────────
elif page == "📈 Occupancy Analysis":
    st.markdown("## Occupancy Analysis")

    tab1, tab2, tab3 = st.tabs(["Zone Comparison", "Error Distribution", "Temporal Drift"])

    with tab1:
        zone_sel = st.multiselect("Compare zones", zones, default=zones[:4])
        if zone_sel:
            fig = go.Figure()
            palette = px.colors.qualitative.Bold
            for i, z in enumerate(zone_sel):
                d = merged[merged["zone"] == z].sort_values("timestamp")
                fig.add_trace(go.Scatter(x=d["timestamp"], y=d["true_occupancy"],
                                         name=f"{z} True", line=dict(color=palette[i % len(palette)], width=1.5)))
                fig.add_trace(go.Scatter(x=d["timestamp"], y=d["estimated_occupancy"],
                                         name=f"{z} Est.", line=dict(color=palette[i % len(palette)], dash="dot", width=1)))
            themed_layout(fig, "Ground Truth vs Estimated Occupancy", height=420)
            fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02))
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        merged["error"] = merged["true_occupancy"] - merged["estimated_occupancy"]
        fig = make_subplots(rows=1, cols=2, subplot_titles=["Error Distribution", "Residual by Zone"])
        fig.add_trace(go.Histogram(x=merged["error"], nbinsx=60,
                                   marker_color="#4fc3f7", name="Error"), row=1, col=1)
        zm_sorted = zone_m.sort_values("MAE", ascending=False)
        colors = ["#f87171" if row["cluster"] == 1 else "#4fc3f7" for _, row in zm_sorted.iterrows()]
        fig.add_trace(go.Bar(x=zm_sorted["zone"], y=zm_sorted["MAE"],
                             marker_color=colors, name="MAE by zone"), row=1, col=2)
        fig.update_layout(paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG,
                          font=dict(color=FONT_COLOR), height=380, showlegend=False,
                          margin=dict(l=40, r=20, t=60, b=40))
        for ax in ["xaxis", "xaxis2", "yaxis", "yaxis2"]:
            fig.update_layout(**{ax: dict(gridcolor=GRID_COLOR)})
        st.plotly_chart(fig, use_container_width=True)
        st.caption("🔴 Red = cluster 1 (high-error zones, e.g. Z18)")

    with tab3:
        # Bias drift over time
        merged["date"] = merged["timestamp"].dt.date
        drift = merged.groupby("date").apply(
            lambda d: (d["estimated_occupancy"] - d["true_occupancy"]).mean()
        ).reset_index(name="bias")
        fig = go.Figure(go.Scatter(x=drift["date"], y=drift["bias"],
                                   fill="tozeroy", line=dict(color="#f59e0b"),
                                   fillcolor="rgba(245,158,11,0.15)"))
        themed_layout(fig, "Daily Mean Bias (Estimated − True)", height=320)
        fig.add_hline(y=0, line_dash="dash", line_color="#7b96b8")
        st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────
# ANOMALY DETECTION
# ─────────────────────────────────────────
elif page == "🚨 Anomaly Detection":
    st.markdown("## Anomaly Detection")

    # Summary
    anom_counts = anomaly_labels["anomaly_type"].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Anomalous Cargo", f"{len(anomaly_labels):,}")
    c2.metric("AFTERHOURS", f"{anom_counts.get('AFTERHOURS', 0):,}")
    c3.metric("STUCK", f"{anom_counts.get('STUCK', 0):,}")
    c4.metric("PINGPONG", f"{anom_counts.get('PINGPONG', 0):,}")

    left, right = st.columns([1, 1.2])

    with left:
        st.markdown("<div class='section-tag'>Anomaly Type Distribution</div>", unsafe_allow_html=True)
        fig = go.Figure(go.Bar(
            x=anom_counts.index, y=anom_counts.values,
            marker_color=["#f59e0b", "#f87171", "#c084fc"],
            text=anom_counts.values, textposition="outside",
            textfont=dict(color=FONT_COLOR)
        ))
        themed_layout(fig, height=300)
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("<div class='section-tag'>Anomalies by Zone</div>", unsafe_allow_html=True)
        anom_events = events[events["anomaly_flag"] == 1]
        by_zone = anom_events.groupby("zone_id").size().reset_index(name="count").sort_values("count", ascending=False)
        fig2 = go.Figure(go.Bar(
            x=by_zone["zone_id"], y=by_zone["count"],
            marker=dict(
                color=by_zone["count"],
                colorscale=[[0, "#1565c0"], [1, "#f87171"]],
                showscale=False
            )
        ))
        themed_layout(fig2, height=300)
        st.plotly_chart(fig2, use_container_width=True)

    # Timeline of anomalies
    st.markdown("<div class='section-tag'>Anomaly Timeline</div>", unsafe_allow_html=True)
    anom_events["date"] = anom_events["timestamp"].dt.date
    timeline = anom_events.groupby(["date", "anomaly_type"]).size().reset_index(name="count")
    fig3 = px.area(timeline, x="date", y="count", color="anomaly_type",
                   color_discrete_map={"AFTERHOURS": "#f59e0b", "STUCK": "#f87171", "PINGPONG": "#c084fc", "PHANTOM": "#4fc3f7"})
    themed_layout(fig3, height=280)
    fig3.update_layout(legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig3, use_container_width=True)

    # Drill-down
    st.markdown("---")
    st.markdown("<div class='section-tag'>Anomaly Event Table</div>", unsafe_allow_html=True)
    atype = st.selectbox("Filter by anomaly type", ["All"] + list(anom_counts.index))
    display_df = anom_events if atype == "All" else anom_events[anom_events["anomaly_type"] == atype]
    st.dataframe(
        display_df[["cargo_id", "cargo_type", "activity", "zone_id", "timestamp", "anomaly_type"]]
        .sort_values("timestamp").head(200),
        use_container_width=True, hide_index=True
    )


# ─────────────────────────────────────────
# CARGO FLOW NETWORK
# ─────────────────────────────────────────
elif page == "🔀 Cargo Flow Network":
    st.markdown("## Cargo Movement Network")

    c1, c2 = st.columns([1, 3])
    with c1:
        n_events = st.slider("Events to visualise", 200, 5000, 1000, step=100)
        cargo_type_filter = st.multiselect("Cargo types", events["cargo_type"].unique(), default=list(events["cargo_type"].unique()))

    filtered = events[events["cargo_type"].isin(cargo_type_filter)]
    movements = (
        filtered.sort_values("timestamp")
        .groupby("cargo_id")
        .apply(lambda g: list(zip(g["zone_id"].iloc[:-1], g["zone_id"].iloc[1:])))
        .explode()
        .dropna()
        .head(n_events)
    )

    edge_counts = {}
    for pair in movements:
        if isinstance(pair, tuple):
            edge_counts[pair] = edge_counts.get(pair, 0) + 1

    G = nx.DiGraph()
    for (src, tgt), w in edge_counts.items():
        G.add_edge(src, tgt, weight=w)

    pos = nx.spring_layout(G, k=1.2, seed=42)

    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]; x1, y1 = pos[v]
        edge_x += [x0, x1, None]; edge_y += [y0, y1, None]

    node_x = [pos[n][0] for n in G.nodes()]
    node_y = [pos[n][1] for n in G.nodes()]
    node_deg = [G.degree(n) for n in G.nodes()]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines",
                             line=dict(color="#1e4a7a", width=1), hoverinfo="none"))
    fig.add_trace(go.Scatter(
        x=node_x, y=node_y, mode="markers+text",
        text=list(G.nodes()), textposition="top center",
        marker=dict(size=[8 + d * 2 for d in node_deg],
                    color=node_deg, colorscale="Blues", showscale=True,
                    colorbar=dict(title="Degree", tickfont=dict(color=FONT_COLOR))),
        hovertemplate="%{text}<br>Degree: %{marker.color}<extra></extra>"
    ))
    themed_layout(fig, "Zone-to-Zone Cargo Flow", height=520)
    fig.update_layout(showlegend=False, xaxis=dict(showgrid=False, visible=False),
                      yaxis=dict(showgrid=False, visible=False))
    st.plotly_chart(fig, use_container_width=True)

    # Top flows table
    st.markdown("**Top 10 Flows**")
    top_flows = sorted(edge_counts.items(), key=lambda x: -x[1])[:10]
    st.dataframe(
        pd.DataFrame([(f"{s}→{t}", w) for (s, t), w in top_flows], columns=["Flow", "Count"]),
        use_container_width=True, hide_index=True
    )


# ─────────────────────────────────────────
# LIVE SIMULATION
# ─────────────────────────────────────────
elif page == "🎬 Live Simulation":
    st.markdown("## Real-Time Cargo Movement Simulator")

    c1, c2 = st.columns([1, 2])
    with c1:
        cargo_type_s = st.selectbox("Cargo type", ["All"] + list(events["cargo_type"].unique()))
        speed = st.select_slider("Speed", ["Slow", "Normal", "Fast"], value="Normal")
        n_moves = st.slider("Movements to replay", 10, 100, 40)
    delay = {"Slow": 0.12, "Normal": 0.05, "Fast": 0.015}[speed]

    moves = events.dropna(subset=["zone_id"])
    if cargo_type_s != "All":
        moves = moves[moves["cargo_type"] == cargo_type_s]

    # Build zone → zone transitions
    move_pairs = (
        moves.sort_values("timestamp")
        .groupby("cargo_id")
        .apply(lambda g: [
            {"cargo_id": g["cargo_id"].iloc[0],
             "from_zone": g["zone_id"].iloc[i],
             "to_zone": g["zone_id"].iloc[i+1],
             "activity": g["activity"].iloc[i+1]}
            for i in range(len(g)-1)
        ])
        .explode()
        .dropna()
        .head(n_moves)
        .tolist()
    )
    move_pairs = [m for m in move_pairs if isinstance(m, dict)]

    zone_positions = {z: (i % 5, i // 5) for i, z in enumerate(zones)}

    start = st.button("▶ Start Simulation", use_container_width=True)
    chart = st.empty()

    if start and move_pairs:
        for move in move_pairs:
            fz, tz = move["from_zone"], move["to_zone"]
            if fz not in zone_positions or tz not in zone_positions:
                continue
            x1, y1 = zone_positions[fz]
            x2, y2 = zone_positions[tz]
            for s in range(15):
                t = s / 14
                cx = x1 + (x2 - x1) * t
                cy = y1 + (y2 - y1) * t

                fig = go.Figure()
                for z, (zx, zy) in zone_positions.items():
                    is_active = z in [fz, tz]
                    fig.add_trace(go.Scatter(
                        x=[zx], y=[zy], mode="markers+text",
                        text=[z], textposition="top center",
                        marker=dict(size=38,
                                    color="#f59e0b" if is_active else "#0d2540",
                                    line=dict(color="#4fc3f7" if is_active else "#1e3050", width=2)),
                        showlegend=False
                    ))
                fig.add_trace(go.Scatter(
                    x=[cx], y=[cy], mode="markers",
                    marker=dict(size=16, color="#4fc3f7",
                                symbol="diamond",
                                line=dict(color="white", width=1.5)),
                    showlegend=False
                ))
                fig.update_layout(
                    title=f"📦 {move['cargo_id'][:8]}… — {fz} → {tz} ({move['activity']})",
                    paper_bgcolor=PAPER_BG, plot_bgcolor=PLOT_BG,
                    font=dict(color=FONT_COLOR),
                    xaxis=dict(visible=False), yaxis=dict(visible=False),
                    height=580, margin=dict(l=10, r=10, t=50, b=10)
                )
                chart.plotly_chart(fig, use_container_width=True)
                time.sleep(delay)
        st.success("✅ Simulation complete")


# ─────────────────────────────────────────
# MANUAL CONTROL
# ─────────────────────────────────────────
elif page == "🎮 Manual Control":
    st.markdown("## Manual Cargo Movement")
    st.markdown("<span style='color:#7b96b8;'>Simulate moving cargo between zones and inspect state transitions.</span>", unsafe_allow_html=True)

    if "movement_log" not in st.session_state:
        st.session_state.movement_log = []

    col1, col2 = st.columns([1, 1.5])

    with col1:
        cargo = st.selectbox("Select Cargo ID", events["cargo_id"].unique()[:500])
        from_zone = st.selectbox("From Zone", zones)
        to_zone = st.selectbox("To Zone", [z for z in zones if z != from_zone])
        activity = st.selectbox("Activity", ["MOVE", "STORE", "PICK", "HOLD", "DISPATCH"])

        if st.button("▶ Execute Movement", use_container_width=True):
            entry = {
                "time": pd.Timestamp.now().strftime("%H:%M:%S"),
                "cargo_id": cargo[:8] + "…",
                "from": from_zone,
                "to": to_zone,
                "activity": activity,
            }
            st.session_state.movement_log.insert(0, entry)
            st.success(f"✅ {cargo[:8]}… moved {from_zone} → {to_zone} [{activity}]")

        if st.button("🗑️ Clear Log", use_container_width=True):
            st.session_state.movement_log = []

    with col2:
        st.markdown("<div class='section-tag'>Movement Log</div>", unsafe_allow_html=True)
        if st.session_state.movement_log:
            log_df = pd.DataFrame(st.session_state.movement_log)
            st.dataframe(log_df, use_container_width=True, hide_index=True)
        else:
            st.info("No movements recorded yet. Execute a movement on the left.")

        # Quick cargo history
        st.markdown("<div class='section-tag'>Cargo History</div>", unsafe_allow_html=True)
        hist = events[events["cargo_id"] == cargo].sort_values("timestamp")
        st.dataframe(
            hist[["timestamp", "activity", "zone_id", "anomaly_type", "noise_flag"]].head(20),
            use_container_width=True, hide_index=True
        )


# ─────────────────────────────────────────
# MODEL EVALUATION
# ─────────────────────────────────────────
elif page == "🏆 Model Evaluation":
    st.markdown("## Model Evaluation")

    # Global metrics hero row
    gm = global_m.iloc[0]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("R²", f"{gm['R2']:.4f}")
    c2.metric("MAE", f"{gm['MAE']:.1f}")
    c3.metric("RMSE", f"{gm['RMSE']:.1f}")
    c4.metric("SMAPE", f"{gm['SMAPE']:.2f}%")
    c5.metric("Temporal Corr.", f"{gm['Temporal_Correlation']:.4f}")

    st.markdown("---")
    tab1, tab2, tab3 = st.tabs(["Scatter: GT vs Estimated", "Zone Leaderboard", "Cluster Analysis"])

    with tab1:
        sample = merged.sample(min(5000, len(merged)), random_state=42)
        fig = go.Figure()
        fig.add_trace(go.Scattergl(
            x=sample["true_occupancy"], y=sample["estimated_occupancy"],
            mode="markers",
            marker=dict(size=3, color="#4fc3f7", opacity=0.4),
            name="Samples"
        ))
        rng = [sample["true_occupancy"].min(), sample["true_occupancy"].max()]
        fig.add_trace(go.Scatter(x=rng, y=rng, mode="lines",
                                 line=dict(color="#f59e0b", dash="dash"), name="Perfect"))
        themed_layout(fig, "Ground Truth vs Estimated Occupancy (sample 5k)", height=420)
        fig.update_layout(xaxis_title="True Occupancy", yaxis_title="Estimated Occupancy")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        zm_sorted = zone_m.sort_values("R2", ascending=False)
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            x=zm_sorted["zone"], y=zm_sorted["R2"],
            marker=dict(
                color=zm_sorted["R2"],
                colorscale=[[0, "#f87171"], [0.5, "#f59e0b"], [1, "#4caf82"]],
                showscale=True,
                colorbar=dict(title="R²", tickfont=dict(color=FONT_COLOR))
            ),
            text=zm_sorted["R2"].round(3), textposition="outside",
            textfont=dict(size=10, color=FONT_COLOR)
        ))
        fig2.add_hline(y=0.9, line_dash="dot", line_color="#7b96b8",
                       annotation_text="R²=0.90 target", annotation_font_color="#7b96b8")
        themed_layout(fig2, "R² by Zone", height=380)
        st.plotly_chart(fig2, use_container_width=True)

    with tab3:
        # Cluster scatter: MAE vs SMAPE coloured by cluster
        cluster_colors = {0: "#4fc3f7", 1: "#f87171", 2: "#4caf82"}
        fig3 = go.Figure()
        for cl in zone_m["cluster"].unique():
            sub = zone_m[zone_m["cluster"] == cl]
            fig3.add_trace(go.Scatter(
                x=sub["MAE"], y=sub["SMAPE"],
                mode="markers+text",
                text=sub["zone"], textposition="top center",
                marker=dict(size=14, color=cluster_colors.get(cl, "#ccc")),
                name=f"Cluster {cl}"
            ))
        themed_layout(fig3, "Zone Clusters: MAE vs SMAPE", height=420)
        fig3.update_layout(xaxis_title="MAE", yaxis_title="SMAPE (%)")
        st.plotly_chart(fig3, use_container_width=True)
        st.caption("Cluster 1 (red) = high-error outlier zones. Cluster 2 (green) = best performers.")
