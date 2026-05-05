import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import networkx as nx
import time

st.set_page_config(page_title="Smart Port Digital Twin", layout="wide")

st.title("🚢 Smart Port Logistics Digital Twin Dashboard")

# -----------------------------
# Load Data
# -----------------------------

events = pd.read_csv("data/raw/scanport_noisy_events.csv")
est_occ = pd.read_csv("data/processed/estimated_occupancy.csv")
merged = pd.read_csv("data/processed/merged_occupancy.csv")

zones = sorted(events["to_zone"].dropna().unique())

gt_col = [c for c in merged.columns if "occupancy" in c and "estimated" not in c][0]

# -----------------------------
# KPI PANEL
# -----------------------------

col1, col2, col3, col4 = st.columns(4)

col1.metric("📦 Cargo Units", len(events["cargo_id"].unique()))
col2.metric("📊 Total Events", len(events))
col3.metric("🏭 Zones", len(zones))
col4.metric("🚚 Movements", len(events.dropna(subset=["from_zone","to_zone"])))

# -----------------------------
# Sidebar Navigation
# -----------------------------

page = st.sidebar.radio(
"Navigation",
[
"Overview",
"Port Map",
"Live Cargo Simulation",
"Manual Cargo Control",
"Cargo Activity Chart",
"Cargo Flow Network",
"Model Evaluation"
]
)

# -----------------------------
# OVERVIEW
# -----------------------------

if page == "Overview":

    st.header("Digital Twin Architecture")

    st.markdown("""
Cargo Scan Events  
⬇  
Synthetic Dataset Generator  
⬇  
Digital Twin Reconstruction  
⬇  
Zone Occupancy Estimation  
⬇  
Interactive Port Monitoring Dashboard
""")

# -----------------------------
# PORT MAP
# -----------------------------

elif page == "Port Map":

    st.header("Warehouse Zone Layout")

    zone_avg = est_occ.groupby("zone")["estimated_occupancy"].mean()

    fig, ax = plt.subplots(figsize=(10,6))

    cols = 4
    rows = int(np.ceil(len(zones)/cols))

    index = 0

    for r in range(rows):
        for c in range(cols):

            if index >= len(zones):
                break

            zone = zones[index]
            val = zone_avg.get(zone,0)

            color = plt.cm.YlOrRd(val/max(zone_avg))

            rect = plt.Rectangle((c,r),1,1,color=color)

            ax.add_patch(rect)

            ax.text(c+0.5,r+0.6,f"📦 {zone}",ha="center",weight="bold")
            ax.text(c+0.5,r+0.3,f"{val:.0f}",ha="center")

            index += 1

    ax.text(1.5,rows+0.6,"🚢 Dock",fontsize=13)
    ax.text(-0.8,rows/2,"🏗 Crane",fontsize=13)
    ax.text(1.5,-1.0,"🚛 Dispatch",fontsize=13)

    ax.set_xlim(0,cols)
    ax.set_ylim(0,rows)

    ax.set_xticks([])
    ax.set_yticks([])

    st.pyplot(fig)

# -----------------------------
# LIVE SIMULATION
# -----------------------------

elif page == "Live Cargo Simulation":

    st.header("Real-Time Cargo Movement Simulator")

    moves = events.dropna(subset=["from_zone","to_zone"]).head(60)

    start = st.button("▶ Start Simulation")

    zone_positions = {}

    cols = 4

    for i,zone in enumerate(zones):

        x = i % cols
        y = i // cols

        zone_positions[zone] = (x,y)

    if start:

        chart = st.empty()

        for _,row in moves.iterrows():

            x1,y1 = zone_positions[row["from_zone"]]
            x2,y2 = zone_positions[row["to_zone"]]

            steps = 20

            for s in range(steps):

                t = s/steps

                x = x1 + (x2-x1)*t
                y = y1 + (y2-y1)*t

                fig = go.Figure()

                for zone,(zx,zy) in zone_positions.items():

                    fig.add_trace(go.Scatter(
                        x=[zx],
                        y=[zy],
                        mode="markers+text",
                        text=f"📦 {zone}",
                        marker=dict(size=45,color="orange"),
                        showlegend=False
                    ))

                fig.add_trace(go.Scatter(
                    x=[x],
                    y=[y],
                    mode="markers",
                    marker=dict(size=18,color="cyan"),
                    showlegend=False
                ))

                fig.update_layout(
                    title=f"Cargo {row['cargo_id']} moving {row['from_zone']} → {row['to_zone']}",
                    xaxis=dict(visible=False),
                    yaxis=dict(visible=False),
                    height=650
                )

                chart.plotly_chart(fig,use_container_width=True)

                time.sleep(0.05)

# -----------------------------
# MANUAL CONTROL
# -----------------------------

elif page == "Manual Cargo Control":

    st.header("Manual Cargo Movement")

    cargo = st.selectbox("Select Cargo",events["cargo_id"].unique())

    from_zone = st.selectbox("From Zone",zones)

    to_zone = st.selectbox("To Zone",zones)

    if st.button("Move Cargo"):

        st.success(f"Cargo {cargo} moved from {from_zone} → {to_zone}")

        st.write({
            "cargo_id": cargo,
            "from_zone": from_zone,
            "to_zone": to_zone
        })

# -----------------------------
# ACTIVITY CHART
# -----------------------------

elif page == "Cargo Activity Chart":

    st.header("Cargo Operations Analytics")

    activity = events["activity"].value_counts()

    fig = go.Figure()

    fig.add_bar(
        x=activity.index,
        y=activity.values
    )

    fig.update_layout(
        title="Activity Distribution",
        xaxis_title="Activity Type",
        yaxis_title="Count"
    )

    st.plotly_chart(fig,use_container_width=True)

# -----------------------------
# FLOW NETWORK
# -----------------------------

elif page == "Cargo Flow Network":

    st.header("Cargo Movement Network")

    movements = events.dropna(subset=["from_zone","to_zone"]).head(100)

    G = nx.DiGraph()

    for _,row in movements.iterrows():

        G.add_edge(row["from_zone"],row["to_zone"])

    fig, ax = plt.subplots(figsize=(8,6))

    pos = nx.spring_layout(G,k=0.8)

    nx.draw(
        G,
        pos,
        with_labels=True,
        node_color="orange",
        node_size=2000,
        ax=ax
    )

    st.pyplot(fig)

# -----------------------------
# MODEL METRICS
# -----------------------------

elif page == "Model Evaluation":

    st.header("Model Performance")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=merged[gt_col],
        y=merged["estimated_occupancy"],
        mode="markers"
    ))

    fig.update_layout(title="Ground Truth vs Estimated Occupancy")

    st.plotly_chart(fig,use_container_width=True)

    mae = (merged[gt_col] - merged["estimated_occupancy"]).abs().mean()
    rmse = ((merged[gt_col] - merged["estimated_occupancy"])**2).mean()**0.5

    non_zero = merged[merged[gt_col]!=0]

    mape = (
        abs((non_zero[gt_col] - non_zero["estimated_occupancy"]) / non_zero[gt_col])
    ).mean()*100

    c1,c2,c3 = st.columns(3)

    c1.metric("MAE",f"{mae:.2f}")
    c2.metric("RMSE",f"{rmse:.2f}")
    c3.metric("MAPE",f"{mape:.2f}%")