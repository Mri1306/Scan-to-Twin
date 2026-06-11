import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import networkx as nx
import time

# ──────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ScanPort-OPS | Digital Twin",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  [data-testid="stAppViewContainer"] { background: #07111f; }
  [data-testid="stSidebar"]          { background: #0b1a2e; border-right: 1px solid #162d4e; }
  .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
  html, body, [class*="css"]         { font-family: 'Inter','Segoe UI',sans-serif; color: #c8d8f0; }
  h1,h2,h3 { color:#e8f0fe; letter-spacing:-0.02em; }

  /* Metric cards */
  [data-testid="metric-container"] {
    background:#0f2040; border:1px solid #1e3a5f;
    border-radius:10px; padding:.9rem 1.1rem;
  }
  [data-testid="stMetricValue"]  { font-size:1.7rem!important; font-weight:700; color:#38bdf8; }
  [data-testid="stMetricLabel"]  { color:#6b8cae!important; font-size:.72rem!important;
                                    text-transform:uppercase; letter-spacing:.07em; }
  [data-testid="stMetricDelta"]  { font-size:.8rem!important; }

  /* Tags */
  .tag { display:inline-block; font-size:.68rem; font-weight:700; letter-spacing:.1em;
         text-transform:uppercase; color:#38bdf8; background:#0a2040;
         border:1px solid #1a4a7a; padding:2px 9px; border-radius:4px; margin-bottom:5px; }
  .tag-warn { color:#f59e0b; background:#1f1400; border-color:#7c5100; }
  .tag-good { color:#34d399; background:#001f14; border-color:#065f46; }
  .tag-bad  { color:#f87171; background:#200a0a; border-color:#7c1a1a; }

  /* Sidebar */
  .stRadio label { font-size:.87rem; color:#8aa8cc; }
  #MainMenu, footer, [data-testid="stDecoration"] { visibility:hidden; display:none; }

  /* Stat pill */
  .stat-pill { background:#0f2040; border:1px solid #1e3a5f; border-radius:8px;
               padding:.5rem .85rem; margin:.3rem 0; font-size:.82rem; }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────
# PLOTLY HELPERS
# ──────────────────────────────────────────────────────────────────
BG  = "#07111f"
GRD = "#162d4e"
FG  = "#c8d8f0"

def tl(fig, title="", h=400):
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=FG)),
        paper_bgcolor=BG, plot_bgcolor=BG,
        font=dict(color=FG, size=12), height=h,
        margin=dict(l=44, r=16, t=48 if title else 18, b=40),
        xaxis=dict(gridcolor=GRD, zerolinecolor=GRD),
        yaxis=dict(gridcolor=GRD, zerolinecolor=GRD),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor=GRD),
    )
    return fig

# ──────────────────────────────────────────────────────────────────
# DATA  (all cached)
# ──────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading events…")
def load_events():
    df = pd.read_csv("data/raw/scanport_noisy_events_cleaned.csv",
                     parse_dates=["timestamp"])
    return df

@st.cache_data(show_spinner="Loading occupancy…")
def load_occ():
    est    = pd.read_csv("data/processed/estimated_occupancy.csv",  parse_dates=["timestamp"])
    merged = pd.read_csv("data/processed/merged_occupancy.csv",     parse_dates=["timestamp"])
    return est, merged

@st.cache_data(show_spinner="Loading metrics…")
def load_metrics():
    gm = pd.read_csv("evaluation/global_metrics_v3.csv")
    zm = pd.read_csv("evaluation/zone_metrics_v3.csv")
    return gm, zm

@st.cache_data(show_spinner="Loading anomaly labels…")
def load_anomalies():
    return pd.read_csv("data/anomaly_labels.csv")

events        = load_events()
est_occ, merged = load_occ()
gm_df, zm_df  = load_metrics()
anom_labels   = load_anomalies()

zones = sorted(events["zone_id"].dropna().unique())

# Pre-compute useful aggregates once
events["hour"]  = events["timestamp"].dt.hour
events["date"]  = events["timestamp"].dt.date

# Anomaly stats come from anomaly_labels (cargo-level) + config knowledge
TOTAL_CARGO_SIM   = 60_000   # from config
TOTAL_EVENTS_SIM  = 450_000  # from config description (~400-450k)
ANOM_CARGO_COUNT  = len(anom_labels)
ANOM_RATE         = ANOM_CARGO_COUNT / TOTAL_CARGO_SIM * 100  # ~3.5%
NOISE_RATE        = 10.0   # from config: missing_scan_probability=0.10 = 10%
MISSCAN_RATE      = 3.0    # from config: misscan_probability=0.03

anom_counts = anom_labels["anomaly_type"].value_counts()

# ──────────────────────────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🏗️ ScanPort-OPS")
    st.markdown("<span style='color:#6b8cae;font-size:.78rem;'>Digital Twin Benchmark v1.0</span>",
                unsafe_allow_html=True)
    st.divider()

    page = st.radio("Navigate", [
        "📊  Overview",
        "🗺️  Port Map",
        "📈  Occupancy Analysis",
        "🚨  Anomaly Breakdown",
        "🔀  Cargo Flow Network",
        "🎬  Live Simulation",
        "🎮  Manual Control",
        "🏆  Model Evaluation",
    ], label_visibility="collapsed")

    st.divider()
    st.markdown("<div class='tag'>Benchmark Stats</div>", unsafe_allow_html=True)
    st.markdown(f"""
<div class='stat-pill'>🏭 <b>20 zones</b> &nbsp;|&nbsp; 30-day sim</div>
<div class='stat-pill'>📦 <b>{TOTAL_CARGO_SIM:,}</b> cargo units</div>
<div class='stat-pill'>⚡ <b>~450k</b> total events</div>
<div class='stat-pill'><span style='color:#f87171'>⚠️ Anomaly rate: <b>{ANOM_RATE:.1f}%</b></span> of cargo</div>
<div class='stat-pill'><span style='color:#f59e0b'>📡 Scan noise: <b>{NOISE_RATE:.0f}%</b></span> missing scans</div>
<div class='stat-pill'><span style='color:#f59e0b'>🔀 Mis-scan: <b>{MISSCAN_RATE:.0f}%</b></span> wrong zone</div>
<div class='stat-pill'>🗓️ Period: <b>Jan 1 – Feb 1, 2026</b></div>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────
# OVERVIEW
# ──────────────────────────────────────────────────────────────────
if page == "📊  Overview":
    st.markdown("## Smart Port Logistics — Digital Twin Dashboard")
    st.markdown("<span style='color:#6b8cae;'>Event-sourced zone occupancy benchmark · scan noise · operational anomalies · 30-day simulation</span>",
                unsafe_allow_html=True)
    st.markdown("---")

    # Hero KPIs
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    c1.metric("Cargo Units",   f"{TOTAL_CARGO_SIM:,}")
    c2.metric("Total Events",  "~450,000")
    c3.metric("Zones",         "20")
    c4.metric("Anomalous Cargo", f"{ANOM_CARGO_COUNT:,}", f"{ANOM_RATE:.1f}% of fleet")
    c5.metric("Missing Scans",  f"{NOISE_RATE:.0f}%",   "of all events")
    c6.metric("Model R²",       f"{gm_df['R2'].iloc[0]:.4f}", "global")

    st.markdown("---")

    left, right = st.columns([1.3, 1])

    with left:
        st.markdown("<div class='tag'>Activity Distribution (sampled events)</div>", unsafe_allow_html=True)
        act = events["activity"].value_counts().reset_index()
        act.columns = ["activity", "count"]
        clrs = ["#38bdf8","#0ea5e9","#0369a1","#7dd3fc"]
        fig = go.Figure(go.Bar(
            x=act["activity"], y=act["count"],
            marker_color=clrs[:len(act)],
            text=act["count"].apply(lambda x: f"{x:,}"),
            textposition="outside", textfont=dict(color=FG,size=11)
        ))
        tl(fig, h=310)
        fig.update_layout(xaxis_title="Activity", yaxis_title="Count")
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("<div class='tag'>Cargo Type Mix</div>", unsafe_allow_html=True)
        ct = events["cargo_type"].value_counts()
        fig2 = go.Figure(go.Pie(
            labels=ct.index, values=ct.values, hole=0.55,
            marker=dict(colors=["#38bdf8","#f59e0b","#f87171","#34d399"]),
            textfont=dict(color=FG,size=12)
        ))
        fig2.update_traces(textposition="outside")
        tl(fig2, h=310)
        fig2.update_layout(legend=dict(orientation="h", y=-0.12))
        st.plotly_chart(fig2, use_container_width=True)

    # Hourly rhythm
    st.markdown("<div class='tag'>Hourly Event Rhythm by Cargo Type</div>", unsafe_allow_html=True)
    hourly = events.groupby(["hour","cargo_type"]).size().reset_index(name="count")
    fig3 = px.area(hourly, x="hour", y="count", color="cargo_type",
                   color_discrete_sequence=["#38bdf8","#f59e0b","#f87171","#34d399"])
    tl(fig3, h=260)
    fig3.update_layout(xaxis_title="Hour of Day", yaxis_title="Event Count",
                       legend=dict(orientation="h",y=1.1))
    st.plotly_chart(fig3, use_container_width=True)

    # Architecture pipeline
    st.markdown("---")
    st.markdown("<div class='tag'>Benchmark Pipeline</div>", unsafe_allow_html=True)
    cols = st.columns(7)
    steps = [
        ("🏭","Cargo\nArrival", "#0f2040"),
        ("📡","Scan\nEvents",   "#0f2040"),
        ("🔀","Noise\nInjection","#1f1400"),
        ("🧠","Digital Twin\nReconstruction","#0f2040"),
        ("📊","Occupancy\nEstimation","#0f2040"),
        ("🚨","Anomaly\nDetection","#1a0a0a"),
        ("🏆","Benchmark\nEvaluation","#001f14"),
    ]
    arrow_colors = ["#38bdf8","#f59e0b","#38bdf8","#38bdf8","#f87171","#34d399"]
    for i,(col,(icon,label,bg)) in enumerate(zip(cols, steps)):
        col.markdown(
            f"<div style='background:{bg};border:1px solid #1e3a5f;border-radius:8px;"
            f"padding:.7rem .4rem;text-align:center;font-size:.78rem;line-height:1.4;'>"
            f"<div style='font-size:1.5rem'>{icon}</div>{label.replace(chr(10),'<br>')}</div>",
            unsafe_allow_html=True
        )


# ──────────────────────────────────────────────────────────────────
# PORT MAP
# ──────────────────────────────────────────────────────────────────
elif page == "🗺️  Port Map":
    st.markdown("## Warehouse Zone Layout")
    st.markdown("<span style='color:#6b8cae;'>Colour = mean estimated occupancy over the simulation period.</span>",
                unsafe_allow_html=True)

    zone_avg  = est_occ.groupby("zone")["estimated_occupancy"].mean()
    zone_std  = est_occ.groupby("zone")["estimated_occupancy"].std()
    zone_max  = est_occ.groupby("zone")["estimated_occupancy"].max()

    # Grid
    cols_n = 5
    zone_list = sorted(zone_avg.index)
    rows_n = int(np.ceil(len(zone_list)/cols_n))

    grid_z, grid_text, grid_hover = [], [], []
    for r in range(rows_n):
        rz, rt, rh = [], [], []
        for c in range(cols_n):
            idx = r*cols_n+c
            if idx < len(zone_list):
                z   = zone_list[idx]
                val = zone_avg.get(z, 0)
                zm_row = zm_df[zm_df["zone"]==z]
                r2 = zm_row["R2"].values[0] if not zm_row.empty else 0
                cl = int(zm_row["cluster"].values[0]) if not zm_row.empty else -1
                rz.append(val); rt.append(z)
                rh.append(f"<b>{z}</b><br>Avg occ: {val:.0f}<br>R²: {r2:.3f}<br>Cluster: {cl}")
            else:
                rz.append(None); rt.append(""); rh.append("")
        grid_z.append(rz); grid_text.append(rt); grid_hover.append(rh)

    fig = go.Figure(go.Heatmap(
        z=grid_z, text=grid_text, customdata=grid_hover,
        texttemplate="%{text}",
        textfont=dict(size=14, color="white"),
        colorscale=[[0,"#0a2040"],[0.35,"#1565c0"],[0.70,"#f59e0b"],[1.0,"#f87171"]],
        showscale=True,
        colorbar=dict(title="Avg Occupancy", tickfont=dict(color=FG)),
        hovertemplate="%{customdata}<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=BG, height=440, font=dict(color=FG),
        xaxis=dict(showticklabels=False, showgrid=False),
        yaxis=dict(showticklabels=False, showgrid=False),
        margin=dict(l=20,r=20,t=20,b=40),
    )
    fig.add_annotation(x=2.2, y=-0.3, text="🚛  Dispatch Gate", showarrow=False,
                       font=dict(color="#6b8cae",size=12), xref="x", yref="y")
    fig.add_annotation(x=-0.45, y=rows_n/2, text="🚢  Dock", showarrow=False,
                       font=dict(color="#6b8cae",size=12), textangle=-90)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    # Zone selector
    sel = st.selectbox("Inspect zone", zone_list)
    z_data = merged[merged["zone"]==sel].sort_values("timestamp")
    zm_row = zm_df[zm_df["zone"]==sel]

    mc1,mc2,mc3,mc4 = st.columns(4)
    mc1.metric("Avg True Occ.",   f"{z_data['true_occupancy'].mean():.0f}")
    mc2.metric("Avg Est. Occ.",   f"{z_data['estimated_occupancy'].mean():.0f}")
    if not zm_row.empty:
        mc3.metric("R²",   f"{zm_row['R2'].values[0]:.3f}")
        mc4.metric("MAE",  f"{zm_row['MAE'].values[0]:.1f}")

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=z_data["timestamp"], y=z_data["true_occupancy"],
                              name="Ground Truth", line=dict(color="#34d399",width=2)))
    fig2.add_trace(go.Scatter(x=z_data["timestamp"], y=z_data["estimated_occupancy"],
                              name="Estimated",    line=dict(color="#38bdf8",width=2,dash="dot")))
    tl(fig2, f"Zone {sel} — Occupancy Over Time", h=320)
    fig2.update_layout(legend=dict(orientation="h",y=1.1))
    st.plotly_chart(fig2, use_container_width=True)


# ──────────────────────────────────────────────────────────────────
# OCCUPANCY ANALYSIS
# ──────────────────────────────────────────────────────────────────
elif page == "📈  Occupancy Analysis":
    st.markdown("## Occupancy Analysis")

    tab1, tab2, tab3 = st.tabs(["Zone Comparison", "Error Distribution", "Temporal Drift"])

    with tab1:
        zone_sel = st.multiselect("Compare zones", zones, default=zones[:4])
        if zone_sel:
            palette = ["#38bdf8","#f59e0b","#f87171","#34d399","#c084fc","#fb923c"]
            fig = go.Figure()
            for i,z in enumerate(zone_sel):
                d = merged[merged["zone"]==z].sort_values("timestamp")
                c = palette[i % len(palette)]
                fig.add_trace(go.Scatter(x=d["timestamp"], y=d["true_occupancy"],
                                         name=f"{z} True",
                                         line=dict(color=c,width=2)))
                fig.add_trace(go.Scatter(x=d["timestamp"], y=d["estimated_occupancy"],
                                         name=f"{z} Est.",
                                         line=dict(color=c,width=1.5,dash="dot"),
                                         opacity=0.7))
            tl(fig, "Ground Truth vs Estimated Occupancy", h=430)
            fig.update_layout(legend=dict(orientation="h",yanchor="bottom",y=1.02))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Select at least one zone.")

    with tab2:
        merged["error"] = merged["true_occupancy"] - merged["estimated_occupancy"]
        fig = make_subplots(rows=1, cols=2,
                            subplot_titles=["Residual Distribution", "MAE by Zone"])
        fig.add_trace(go.Histogram(x=merged["error"], nbinsx=80,
                                   marker_color="#38bdf8", name="Residual"), row=1, col=1)
        zm_s = zm_df.sort_values("MAE", ascending=False)
        bar_colors = ["#f87171" if r["cluster"]==1 else "#34d399" if r["cluster"]==2
                      else "#38bdf8" for _,r in zm_s.iterrows()]
        fig.add_trace(go.Bar(x=zm_s["zone"], y=zm_s["MAE"],
                             marker_color=bar_colors, name="MAE"), row=1, col=2)
        fig.update_layout(paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=FG),
                          height=400, showlegend=False,
                          margin=dict(l=44,r=16,t=60,b=40))
        for ax in ["xaxis","xaxis2","yaxis","yaxis2"]:
            fig.update_layout(**{ax: dict(gridcolor=GRD, color=FG)})
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(
            "<span class='tag tag-bad'>Red = Cluster 1 (Z18 outlier)</span> &nbsp;"
            "<span class='tag tag-good'>Green = Cluster 2 (best performers)</span>",
            unsafe_allow_html=True)

    with tab3:
        merged["date2"] = pd.to_datetime(merged["timestamp"]).dt.date
        drift = merged.groupby("date2").apply(
            lambda d: (d["estimated_occupancy"] - d["true_occupancy"]).mean()
        ).reset_index(name="bias")
        rmse_t = merged.groupby("date2").apply(
            lambda d: np.sqrt(((d["estimated_occupancy"]-d["true_occupancy"])**2).mean())
        ).reset_index(name="rmse")
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            subplot_titles=["Daily Bias (Est − True)", "Daily RMSE"])
        fig.add_trace(go.Scatter(x=drift["date2"], y=drift["bias"],
                                 fill="tozeroy", line=dict(color="#f59e0b"),
                                 fillcolor="rgba(245,158,11,.15)", name="Bias"), row=1, col=1)
        fig.add_hline(y=0, line_dash="dash", line_color="#6b8cae", row=1, col=1)
        fig.add_trace(go.Scatter(x=rmse_t["date2"], y=rmse_t["rmse"],
                                 fill="tozeroy", line=dict(color="#f87171"),
                                 fillcolor="rgba(248,113,113,.15)", name="RMSE"), row=2, col=1)
        fig.update_layout(paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=FG),
                          height=440, showlegend=False, margin=dict(l=44,r=16,t=50,b=40))
        for ax in ["xaxis","xaxis2","yaxis","yaxis2"]:
            fig.update_layout(**{ax: dict(gridcolor=GRD, color=FG)})
        st.plotly_chart(fig, use_container_width=True)


# ──────────────────────────────────────────────────────────────────
# ANOMALY BREAKDOWN
# ──────────────────────────────────────────────────────────────────
elif page == "🚨  Anomaly Breakdown":
    st.markdown("## Anomaly Detection & Analysis")
    st.markdown(
        "<span style='color:#6b8cae;'>Anomaly labels are cargo-level ground truth from the 30-day simulation "
        "(60,000 cargo units). Types: AFTERHOURS · STUCK · PINGPONG</span>",
        unsafe_allow_html=True)
    st.markdown("---")

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total Anomalous Cargo", f"{ANOM_CARGO_COUNT:,}",
              f"{ANOM_RATE:.2f}% of 60k fleet")
    c2.metric("AFTERHOURS", f"{anom_counts.get('AFTERHOURS',0):,}",
              "Activity 01:00–04:00")
    c3.metric("STUCK",      f"{anom_counts.get('STUCK',0):,}",
              "Dwell ×2 threshold")
    c4.metric("PINGPONG",   f"{anom_counts.get('PINGPONG',0):,}",
              "≥3 back-and-forth moves")

    st.markdown("---")
    left, right = st.columns(2)

    with left:
        st.markdown("<div class='tag'>Anomaly Type Distribution</div>", unsafe_allow_html=True)
        fig = go.Figure(go.Bar(
            x=anom_counts.index, y=anom_counts.values,
            marker_color=["#f59e0b","#f87171","#c084fc"],
            text=anom_counts.values, textposition="outside",
            textfont=dict(color=FG)
        ))
        tl(fig, h=300)
        fig.update_layout(xaxis_title="Anomaly Type", yaxis_title="Cargo Count",
                          yaxis=dict(range=[0, anom_counts.max()*1.2]))
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("<div class='tag'>Proportion Breakdown</div>", unsafe_allow_html=True)
        labels_ext = list(anom_counts.index) + ["Normal Cargo"]
        vals_ext   = list(anom_counts.values) + [TOTAL_CARGO_SIM - ANOM_CARGO_COUNT]
        fig2 = go.Figure(go.Pie(
            labels=labels_ext, values=vals_ext, hole=0.6,
            marker=dict(colors=["#f59e0b","#f87171","#c084fc","#1e3a5f"]),
            textfont=dict(color=FG)
        ))
        fig2.update_traces(textposition="outside")
        tl(fig2, h=300)
        fig2.update_layout(legend=dict(orientation="h", y=-0.12))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.markdown("<div class='tag'>Anomaly Definitions</div>", unsafe_allow_html=True)
    d1,d2,d3 = st.columns(3)
    with d1:
        st.markdown("""
**🌙 AFTERHOURS**
Cargo movement detected between 01:00–04:00.
Indicates unauthorised or unscheduled operations.
""")
    with d2:
        st.markdown("""
**⏱️ STUCK**
Cargo dwell time exceeds 2× the type-specific mean.
Indicates processing bottleneck or forgotten cargo.
""")
    with d3:
        st.markdown("""
**🏓 PINGPONG**
Same cargo moves back and forth ≥3 times.
Indicates routing errors or scan mis-attribution.
""")

    st.markdown("---")
    st.markdown("<div class='tag'>Anomaly Table</div>", unsafe_allow_html=True)
    atype = st.selectbox("Filter by type", ["All"] + list(anom_counts.index))
    disp = anom_labels if atype=="All" else anom_labels[anom_labels["anomaly_type"]==atype]
    st.dataframe(disp.reset_index(drop=True), use_container_width=True, hide_index=True,
                 height=320)


# ──────────────────────────────────────────────────────────────────
# CARGO FLOW NETWORK
# ──────────────────────────────────────────────────────────────────
elif page == "🔀  Cargo Flow Network":
    st.markdown("## Cargo Movement Network")
    st.markdown("<span style='color:#6b8cae;'>Zone-to-zone transitions derived from cargo event sequences.</span>",
                unsafe_allow_html=True)

    c1,c2 = st.columns([1,3])
    with c1:
        n_cargo   = st.slider("Cargo to include", 500, 10000, 3000, step=500)
        ct_filter = st.multiselect("Cargo type", events["cargo_type"].unique(),
                                   default=list(events["cargo_type"].unique()))

    subset = events[events["cargo_type"].isin(ct_filter)].sort_values("timestamp")
    cargo_ids = subset["cargo_id"].unique()[:n_cargo]
    subset = subset[subset["cargo_id"].isin(cargo_ids)]

    # Build transitions
    edge_w = {}
    for cid, grp in subset.groupby("cargo_id"):
        zs = grp["zone_id"].tolist()
        for a,b in zip(zs[:-1], zs[1:]):
            if a != b:
                edge_w[(a,b)] = edge_w.get((a,b),0)+1

    G = nx.DiGraph()
    for (s,t),w in edge_w.items():
        G.add_edge(s,t,weight=w)

    pos = nx.spring_layout(G, k=1.4, seed=42)
    ex,ey = [],[]
    for u,v in G.edges():
        x0,y0=pos[u]; x1,y1=pos[v]
        ex+=[x0,x1,None]; ey+=[y0,y1,None]

    nx_nodes = list(G.nodes())
    node_deg = [G.degree(n) for n in nx_nodes]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ex,y=ey,mode="lines",
                             line=dict(color="#1e3a5f",width=1.2),hoverinfo="none"))
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in nx_nodes],
        y=[pos[n][1] for n in nx_nodes],
        mode="markers+text", text=nx_nodes, textposition="top center",
        textfont=dict(size=11,color=FG),
        marker=dict(size=[10+d*2 for d in node_deg],
                    color=node_deg,
                    colorscale=[[0,"#0a2040"],[0.5,"#0ea5e9"],[1,"#38bdf8"]],
                    showscale=True,
                    colorbar=dict(title="Degree",tickfont=dict(color=FG)),
                    line=dict(color="#38bdf8",width=1)),
        hovertemplate="%{text}<br>Degree: %{marker.color}<extra></extra>"
    ))
    tl(fig, "Zone-to-Zone Cargo Flow", h=520)
    fig.update_layout(showlegend=False,
                      xaxis=dict(showgrid=False,visible=False),
                      yaxis=dict(showgrid=False,visible=False))
    st.plotly_chart(fig, use_container_width=True)

    # Top flows
    top = sorted(edge_w.items(), key=lambda x:-x[1])[:10]
    tf = pd.DataFrame([(f"{s} → {t}", w) for (s,t),w in top], columns=["Flow","Count"])
    st.markdown("<div class='tag'>Top 10 Cargo Flows</div>", unsafe_allow_html=True)
    st.dataframe(tf, use_container_width=True, hide_index=True)


# ──────────────────────────────────────────────────────────────────
# LIVE SIMULATION
# ──────────────────────────────────────────────────────────────────
elif page == "🎬  Live Simulation":
    st.markdown("## Real-Time Cargo Movement Simulator")

    c1,c2,c3 = st.columns(3)
    with c1:
        ct_s   = st.selectbox("Cargo type", ["All"]+list(events["cargo_type"].unique()))
    with c2:
        speed  = st.select_slider("Speed", ["Slow","Normal","Fast"], value="Normal")
    with c3:
        n_mov  = st.slider("Movements", 10, 80, 30)

    delay = {"Slow":0.12,"Normal":0.055,"Fast":0.018}[speed]

    filt = events if ct_s=="All" else events[events["cargo_type"]==ct_s]

    # Build zone→zone moves from actual data
    all_moves = []
    for cid, grp in filt.sort_values("timestamp").groupby("cargo_id"):
        rows = grp[["zone_id","activity","cargo_type"]].values.tolist()
        for i in range(len(rows)-1):
            fz = rows[i][0]; tz = rows[i+1][0]
            if fz != tz and pd.notna(fz) and pd.notna(tz):
                all_moves.append({"cargo_id": cid, "from": fz, "to": tz,
                                  "activity": rows[i+1][1], "type": rows[i][2]})
        if len(all_moves) >= n_mov:
            break

    move_list = all_moves[:n_mov]

    zpos = {z: (i%5, i//5) for i,z in enumerate(zones)}
    type_colors = {"BULK":"#38bdf8","CONTAINER":"#f59e0b",
                   "HAZMAT":"#f87171","EXPRESS":"#34d399"}

    start_btn = st.button("▶ Start Simulation", use_container_width=True)
    status_box = st.empty()
    chart      = st.empty()

    if start_btn:
        for mv in move_list:
            fz,tz = mv["from"], mv["to"]
            if fz not in zpos or tz not in zpos:
                continue
            x1,y1=zpos[fz]; x2,y2=zpos[tz]
            col = type_colors.get(mv["type"],"#38bdf8")
            status_box.markdown(
                f"<div class='stat-pill'>📦 <b>{mv['cargo_id'][:10]}…</b> &nbsp;"
                f"<span style='color:{col}'>[{mv['type']}]</span> &nbsp;"
                f"{fz} → {tz} &nbsp; <span style='color:#6b8cae'>{mv['activity']}</span></div>",
                unsafe_allow_html=True
            )
            for s in range(16):
                t  = s/15
                cx = x1+(x2-x1)*t
                cy = y1+(y2-y1)*t
                fig = go.Figure()
                for z,(zx,zy) in zpos.items():
                    active = z in [fz,tz]
                    fig.add_trace(go.Scatter(
                        x=[zx],y=[zy],mode="markers+text",
                        text=[z],textposition="top center",
                        textfont=dict(size=11,color=FG),
                        marker=dict(size=42,
                                    color=col if active else "#0f2040",
                                    line=dict(color=col if active else GRD,width=2)),
                        showlegend=False
                    ))
                fig.add_trace(go.Scatter(
                    x=[cx],y=[cy],mode="markers",
                    marker=dict(size=18,color=col,symbol="diamond",
                                line=dict(color="white",width=2)),
                    showlegend=False
                ))
                fig.update_layout(
                    title=f"📦 {mv['cargo_id'][:12]}…  [{mv['type']}]  {fz} → {tz}  ({mv['activity']})",
                    paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=FG),
                    xaxis=dict(visible=False), yaxis=dict(visible=False),
                    height=560, margin=dict(l=10,r=10,t=50,b=10)
                )
                chart.plotly_chart(fig, use_container_width=True)
                time.sleep(delay)
        status_box.success("✅ Simulation complete")


# ──────────────────────────────────────────────────────────────────
# MANUAL CONTROL
# ──────────────────────────────────────────────────────────────────
elif page == "🎮  Manual Control":
    st.markdown("## Manual Cargo Movement")
    st.markdown("<span style='color:#6b8cae;'>Simulate state transitions for any cargo unit and review its real event history.</span>",
                unsafe_allow_html=True)

    if "log" not in st.session_state:
        st.session_state.log = []

    left, right = st.columns([1,1.6])

    with left:
        st.markdown("<div class='tag'>Move Cargo</div>", unsafe_allow_html=True)
        all_cargos = sorted(events["cargo_id"].unique())
        cargo = st.selectbox("Cargo ID", all_cargos[:1000])
        from_z = st.selectbox("From Zone", zones)
        to_z   = st.selectbox("To Zone",   [z for z in zones if z!=from_z])
        act    = st.selectbox("Activity",  ["MOVE","STORE","PICK","HOLD","DISPATCH"])

        if st.button("▶ Execute", use_container_width=True):
            st.session_state.log.insert(0, {
                "Time":     pd.Timestamp.now().strftime("%H:%M:%S"),
                "Cargo":    cargo[:10]+"…",
                "From":     from_z,
                "To":       to_z,
                "Activity": act,
            })
            st.success(f"✅ {cargo[:10]}… → {from_z} → {to_z} [{act}]")

        if st.button("🗑️ Clear log", use_container_width=True):
            st.session_state.log = []

        # Cargo stats
        cargo_hist = events[events["cargo_id"]==cargo]
        if not cargo_hist.empty:
            st.markdown("---")
            st.markdown("<div class='tag'>Cargo Info</div>", unsafe_allow_html=True)
            st.markdown(f"""
<div class='stat-pill'>Type: <b>{cargo_hist['cargo_type'].iloc[0]}</b></div>
<div class='stat-pill'>Events: <b>{len(cargo_hist)}</b></div>
<div class='stat-pill'>Zones visited: <b>{cargo_hist['zone_id'].nunique()}</b></div>
""", unsafe_allow_html=True)

    with right:
        st.markdown("<div class='tag'>Movement Log</div>", unsafe_allow_html=True)
        if st.session_state.log:
            st.dataframe(pd.DataFrame(st.session_state.log),
                         use_container_width=True, hide_index=True, height=200)
        else:
            st.info("No movements logged yet.")

        st.markdown("<div class='tag'>Real Event History for Selected Cargo</div>", unsafe_allow_html=True)
        hist = events[events["cargo_id"]==cargo].sort_values("timestamp")
        st.dataframe(
            hist[["timestamp","activity","zone_id","size_weight"]].rename(
                columns={"zone_id":"zone","size_weight":"weight"}
            ),
            use_container_width=True, hide_index=True, height=320
        )


# ──────────────────────────────────────────────────────────────────
# MODEL EVALUATION
# ──────────────────────────────────────────────────────────────────
elif page == "🏆  Model Evaluation":
    st.markdown("## Model Evaluation")
    st.markdown("<span style='color:#6b8cae;'>Digital twin occupancy estimation vs ground truth — 30-day simulation, 20 zones, 30-min snapshots.</span>",
                unsafe_allow_html=True)
    st.markdown("---")

    gm = gm_df.iloc[0]

    # Hero metrics with colour deltas
    c1,c2,c3,c4,c5,c6 = st.columns(6)
    c1.metric("R²",             f"{gm['R2']:.4f}",      "↑ Strong")
    c2.metric("Temp. Corr.",    f"{gm['Temporal_Correlation']:.4f}", "↑ Excellent")
    c3.metric("NRMSE",          f"{gm['NRMSE']:.4f}",   "Normalised")
    c4.metric("MAE",            f"{gm['MAE']:.1f}",     "units")
    c5.metric("RMSE",           f"{gm['RMSE']:.1f}",    "units")
    c6.metric("SMAPE",          f"{gm['SMAPE']:.2f}%",  "Symmetric")

    st.markdown("---")
    tab1, tab2, tab3 = st.tabs(["GT vs Estimated Scatter", "Zone Leaderboard", "Cluster Analysis"])

    with tab1:
        samp = merged.sample(min(6000,len(merged)), random_state=42)
        lim  = max(samp["true_occupancy"].max(), samp["estimated_occupancy"].max())
        fig  = go.Figure()
        fig.add_trace(go.Scattergl(
            x=samp["true_occupancy"], y=samp["estimated_occupancy"],
            mode="markers", marker=dict(size=3,color="#38bdf8",opacity=0.35),
            name="Samples"
        ))
        fig.add_trace(go.Scatter(x=[0,lim],y=[0,lim],mode="lines",
                                 line=dict(color="#34d399",dash="dash",width=2),
                                 name="Perfect fit"))
        tl(fig, "Ground Truth vs Estimated Occupancy (6k sample)", h=440)
        fig.update_layout(xaxis_title="True Occupancy",
                          yaxis_title="Estimated Occupancy",
                          legend=dict(orientation="h",y=1.1))
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Global R² = **{gm['R2']:.4f}** — most points cluster tightly around the ideal line. "
                   f"Z18 (high-capacity outlier) pulls MAE up.")

    with tab2:
        zm_s = zm_df.sort_values("R2", ascending=False).reset_index(drop=True)
        zm_s["rank"] = range(1, len(zm_s)+1)
        bar_c = ["#f87171" if r["cluster"]==1 else
                 "#34d399" if r["cluster"]==2 else
                 "#38bdf8" for _,r in zm_s.iterrows()]
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=zm_s["zone"], y=zm_s["R2"],
                              marker_color=bar_c,
                              text=zm_s["R2"].round(3),
                              textposition="outside",
                              textfont=dict(size=10,color=FG)))
        fig2.add_hline(y=0.90, line_dash="dot", line_color="#6b8cae",
                       annotation_text="R²=0.90 baseline",
                       annotation_font_color="#6b8cae")
        tl(fig2, "R² by Zone", h=390)
        fig2.update_layout(yaxis=dict(range=[0,1.02]))
        st.plotly_chart(fig2, use_container_width=True)

        st.dataframe(
            zm_df.sort_values("R2", ascending=False)
            .assign(cluster=lambda d: d["cluster"].map({0:"Avg",1:"⚠️ Outlier",2:"✅ Best"}))
            .rename(columns={"cluster":"Group"}),
            use_container_width=True, hide_index=True
        )

    with tab3:
        fig3 = go.Figure()
        cmap = {0:"#38bdf8", 1:"#f87171", 2:"#34d399"}
        for cl in sorted(zm_df["cluster"].unique()):
            sub = zm_df[zm_df["cluster"]==cl]
            label = {0:"Cluster 0 — Average",1:"Cluster 1 — Outlier (Z18)",
                     2:"Cluster 2 — Best"}[cl]
            fig3.add_trace(go.Scatter(
                x=sub["MAE"], y=sub["SMAPE"],
                mode="markers+text", text=sub["zone"],
                textposition="top center",
                textfont=dict(size=11,color=FG),
                marker=dict(size=16,color=cmap[cl],
                            line=dict(color="white",width=1.5)),
                name=label
            ))
        tl(fig3, "Zone Clusters: MAE vs SMAPE", h=440)
        fig3.update_layout(xaxis_title="MAE (occupancy units)",
                           yaxis_title="SMAPE (%)",
                           legend=dict(orientation="h",y=1.1))
        st.plotly_chart(fig3, use_container_width=True)
        st.caption("**Z18** (red) is a high-capacity zone (~300 units) causing inflated absolute error; "
                   "its R² drops to 0.30 — a known limitation documented in the benchmark.")
