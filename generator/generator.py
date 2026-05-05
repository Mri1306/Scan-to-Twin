# ==========================================================
# ScanPort-OPS Benchmark Generator
# generator.py
# ==========================================================

import numpy as np
import pandas as pd
import yaml
import random
from datetime import datetime, timedelta
import uuid


# ==========================================================
# Utility Functions
# ==========================================================

def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def set_random_seeds(config: dict):
    seed = config["reproducibility"]["random_seed"]
    np.random.seed(seed)
    random.seed(seed)


def generate_cargo_id():
    return str(uuid.uuid4())[:8]


# ==========================================================
# CLEAN EVENT GENERATION
# ==========================================================
def generate_clean_events(config):

    set_random_seeds(config)

    NUM_ZONES = config["simulation"]["num_zones"]
    NUM_CARGO = config["simulation"]["num_cargo"]
    SIM_DAYS = config["simulation"]["duration_days"]

    START_TIME = datetime.fromisoformat(config["simulation"]["start_datetime"])

    zones = [f"Z{i}" for i in range(1, NUM_ZONES+1)]

    cargo_types = list(config["cargo"]["types"].keys())

    total_minutes = SIM_DAYS * 24 * 60

    anomaly_types = list(config["anomalies"]["types"].keys())
    injection_rate = config["anomalies"]["injection_rate"]

    cargo_ids = [generate_cargo_id() for _ in range(NUM_CARGO)]

    num_anomalies = int(NUM_CARGO * injection_rate)

    anomalous_cargo = random.sample(cargo_ids, num_anomalies)

    anomaly_map = {
        cid: random.choice(anomaly_types)
        for cid in anomalous_cargo
    }

    events = []
    event_id = 1

    for cargo_id in cargo_ids:

        cargo_type = random.choice(cargo_types)

        size_weight = np.random.uniform(
            config["cargo"]["size_weight"]["min"],
            config["cargo"]["size_weight"]["max"]
        )

        arrival_offset = np.random.randint(0, total_minutes)

        arrival_time = START_TIME + timedelta(minutes=int(arrival_offset))

        current_zone = random.choice(zones)

        is_anomalous = cargo_id in anomaly_map
        anomaly_type = anomaly_map.get(cargo_id, None)

        # ARRIVE
        events.append([
            event_id, cargo_id, cargo_type,
            "ARRIVE", None, current_zone,
            arrival_time, size_weight,
            0, None
        ])
        event_id += 1

        # STORE
        store_time = arrival_time + timedelta(hours=1)

        events.append([
            event_id, cargo_id, cargo_type,
            "STORE", None, current_zone,
            store_time, size_weight,
            0, None
        ])
        event_id += 1

        last_time = store_time

        avg_moves = config["events"]["average_moves_per_cargo"]
        max_moves = config["events"]["max_moves_per_cargo"]

        num_moves = np.random.randint(avg_moves, max_moves+1)

        for i in range(num_moves):

            anomaly_flag = 0
            event_anomaly_type = None

            move_delay = np.random.exponential(3)

            move_time = last_time + timedelta(hours=float(move_delay))

            next_zone = random.choice(zones)

            # PINGPONG anomaly
            if is_anomalous and anomaly_type == "PINGPONG":

                if random.random() < 0.4:
                    next_zone = current_zone
                    anomaly_flag = 1
                    event_anomaly_type = "PINGPONG"

            # AFTERHOURS anomaly
            if is_anomalous and anomaly_type == "AFTERHOURS":

                move_time = move_time.replace(
                    hour=random.randint(1,4),
                    minute=random.randint(0,59)
                )

                anomaly_flag = 1
                event_anomaly_type = "AFTERHOURS"

            events.append([
                event_id,
                cargo_id,
                cargo_type,
                "MOVE",
                current_zone,
                next_zone,
                move_time,
                size_weight,
                anomaly_flag,
                event_anomaly_type
            ])

            event_id += 1

            current_zone = next_zone
            last_time = move_time

        dispatch_delay = np.random.exponential(4)

        anomaly_flag = 0
        event_anomaly_type = None

        if is_anomalous and anomaly_type == "STUCK":

            multiplier = config["anomalies"]["types"]["STUCK"]["dwell_multiplier_threshold"]

            dispatch_delay *= multiplier

            anomaly_flag = 1
            event_anomaly_type = "STUCK"

        dispatch_time = last_time + timedelta(hours=float(dispatch_delay))

        if not (is_anomalous and anomaly_type == "PHANTOM"):

            events.append([
                event_id,
                cargo_id,
                cargo_type,
                "DISPATCH",
                current_zone,
                None,
                dispatch_time,
                size_weight,
                anomaly_flag,
                event_anomaly_type
            ])

            event_id += 1

    columns = [
        "event_id",
        "cargo_id",
        "cargo_type",
        "activity",
        "from_zone",
        "to_zone",
        "timestamp",
        "size_weight",
        "anomaly_flag",
        "anomaly_type"
    ]

    df = pd.DataFrame(events, columns=columns)

    df.sort_values("timestamp", inplace=True)

    df.reset_index(drop=True, inplace=True)

    return df


# ==========================================================
# NOISY EVENT GENERATION
# ==========================================================

def generate_noisy_events(clean_df: pd.DataFrame, config: dict):

    df = clean_df.copy()

    PMISS = config["noise"]["missing_scan_probability"]
    PERR = config["noise"]["misscan_probability"]
    DELAY_MEAN = config["noise"]["delay_distribution"]["mean_minutes"]

    # missing scans

    mask_missing = np.random.rand(len(df)) < PMISS
    df = df[~mask_missing]

    # misscan

    zones = df["to_zone"].dropna().unique()

    mask_misscan = np.random.rand(len(df)) < PERR

    df.loc[mask_misscan, "to_zone"] = np.random.choice(zones)

    # delay injection

    def add_delay(ts):

        delay = np.random.exponential(DELAY_MEAN)

        return ts + timedelta(minutes=float(delay))

    df["timestamp"] = df["timestamp"].apply(add_delay)

    df["noise_flag"] = 1

    df.sort_values("timestamp", inplace=True)

    df.reset_index(drop=True, inplace=True)

    return df


# ==========================================================
# OCCUPANCY GROUND TRUTH
# ==========================================================

def generate_occupancy_ground_truth(clean_df: pd.DataFrame, config: dict):

    zones = clean_df["to_zone"].dropna().unique()

    snapshot_minutes = config["simulation"]["snapshot_interval_minutes"]

    start_time = clean_df["timestamp"].min()
    end_time = clean_df["timestamp"].max()

    snapshots = pd.date_range(start=start_time,
                              end=end_time,
                              freq=f"{snapshot_minutes}min")

    occupancy_records = []

    for ts in snapshots:

        active = clean_df[
            (clean_df["timestamp"] <= ts) &
            (clean_df["activity"] != "DISPATCH")
        ]

        for zone in zones:

            count = active[active["to_zone"] == zone].shape[0]

            occupancy_records.append([ts, zone, count])

    occ_df = pd.DataFrame(
        occupancy_records,
        columns=["timestamp", "zone_id", "true_occupancy"]
    )

    return occ_df


# ==========================================================
# CARGO FINAL STATE
# ==========================================================

def generate_cargo_state_ground_truth(clean_df: pd.DataFrame):

    final_states = clean_df.sort_values("timestamp") \
        .groupby("cargo_id") \
        .tail(1)

    state_df = final_states[[
        "cargo_id",
        "activity",
        "to_zone"
    ]].rename(columns={
        "activity": "final_state",
        "to_zone": "final_zone"
    })

    return state_df