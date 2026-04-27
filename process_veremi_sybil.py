#!/usr/bin/env python3
"""
VeReMi Sybil Detection — CORRECT Approach
==========================================

CORE IDEA: Sybil = multiple IDs behaving like ONE vehicle.
Detection uses TYPE 3 (received BSMs = CLAIMED positions, where lies happen).

Detection Strategies:
1. Physics Violations — impossible speed between claimed positions
2. Identity Clustering — different sender IDs with same trajectory  
3. Position Overlap — multiple IDs at same place at same time
4. Teleportation — sudden large position jumps
5. Behavioral Similarity — identical speed/acceleration/heading patterns

Pipeline:
  Step 1: Load Type 3 data (received BSMs with sender pseudonym)
  Step 2: Group by sender → per-sender behavioral features
  Step 3: Cross-sender comparison → find identity clusters  
  Step 4: Combine features → train Random Forest
"""

import json
import os
import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path
from itertools import combinations
from scipy.spatial.distance import euclidean
from scipy.stats import pearsonr
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

EXTRACT_DIR = os.path.join("data", "veremi_final_dataset", "extracted")
OUTPUT_DIR = os.path.join("data", "veremi_final_dataset")


# =====================================================================
# STEP 1: Parse Type 3 Messages (Received BSMs — where lies happen)
# =====================================================================

def parse_type3_from_all_scenarios():
    """
    Parse ONLY Type 3 messages (received BSMs) from all extracted scenarios.
    Type 3 has: sender pseudonym, claimed position, claimed speed, RSSI.
    """
    print("=" * 60)
    print("STEP 1: Parsing Type 3 Messages (Received BSMs)")
    print("=" * 60)

    all_records = []
    scenario_dirs = sorted([
        d for d in os.listdir(EXTRACT_DIR)
        if os.path.isdir(os.path.join(EXTRACT_DIR, d))
    ])

    print(f"Found {len(scenario_dirs)} extracted scenarios")

    for sc_name in scenario_dirs:
        sc_path = os.path.join(EXTRACT_DIR, sc_name)

        # Find results directory (nested deep in extracted archive)
        results_dir = None
        for root, dirs, files in os.walk(sc_path):
            if any(f.endswith(".json") for f in files) and "results" in root.lower():
                results_dir = root
                break
        if not results_dir:
            for root, dirs, files in os.walk(sc_path):
                if any(f.endswith(".json") for f in files):
                    results_dir = root
                    break
        if not results_dir:
            continue

        json_files = sorted([f for f in os.listdir(results_dir) if f.endswith(".json")])

        # Build pseudo -> attack_type mapping from filenames
        # Format: JSONlog-{nodeID}-{pseudonym}-A{attackType}.json
        pseudo_to_attack = {}
        node_to_pseudo = {}
        for jf in json_files:
            parts = jf.replace(".json", "").split("-")
            if len(parts) >= 4:
                node_id = int(parts[1])
                pseudo = int(parts[2])
                atk = int(parts[3].replace("A", ""))
                pseudo_to_attack[pseudo] = atk
                node_to_pseudo[node_id] = pseudo

        n_attackers = sum(1 for v in pseudo_to_attack.values() if v > 0)
        if not pseudo_to_attack:
            continue

        scenario_records = []

        # Parse each file — extract ONLY type 3 messages
        for jf in json_files:
            parts = jf.replace(".json", "").split("-")
            receiver_node = int(parts[1])
            receiver_pseudo = int(parts[2])

            fp = os.path.join(results_dir, jf)
            try:
                with open(fp, "r") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            msg = json.loads(line)
                        except json.JSONDecodeError:
                            continue

                        if msg.get("type") != 3:
                            continue

                        sender_pseudo = msg.get("sender", 0)
                        sender_attack = pseudo_to_attack.get(sender_pseudo, -1)

                        pos = msg.get("pos", [0, 0, 0])
                        pos_noise = msg.get("pos_noise", [0, 0, 0])
                        spd = msg.get("spd", [0, 0, 0])
                        spd_noise = msg.get("spd_noise", [0, 0, 0])

                        scenario_records.append({
                            "sender_pseudo": sender_pseudo,
                            "receiver_pseudo": receiver_pseudo,
                            "rcv_time": msg.get("rcvTime", 0),
                            "send_time": msg.get("sendTime", 0),
                            "message_id": msg.get("messageID", 0),
                            # CLAIMED position (this is where attackers LIE)
                            "claimed_x": pos[0] if len(pos) > 0 else 0,
                            "claimed_y": pos[1] if len(pos) > 1 else 0,
                            "claimed_x_noise": pos_noise[0] if len(pos_noise) > 0 else 0,
                            "claimed_y_noise": pos_noise[1] if len(pos_noise) > 1 else 0,
                            # CLAIMED speed
                            "claimed_spd_x": spd[0] if len(spd) > 0 else 0,
                            "claimed_spd_y": spd[1] if len(spd) > 1 else 0,
                            "rssi": msg.get("RSSI", 0),
                            # Ground truth from filename
                            "attack_type": sender_attack,
                            "scenario": sc_name,
                        })
            except Exception as e:
                continue

        if scenario_records:
            all_records.extend(scenario_records)
            n_msgs = len(scenario_records)
            senders = set(r["sender_pseudo"] for r in scenario_records)
            print(f"  {sc_name}: {n_msgs} type3 msgs, {len(senders)} senders, {n_attackers} attackers")

    df = pd.DataFrame(all_records)
    
    if df.empty:
        print("[ERROR] No Type 3 messages parsed!")
        return df

    print(f"\nTotal Type 3 messages: {len(df)}")
    print(f"Unique senders: {df['sender_pseudo'].nunique()}")
    
    known = df[df["attack_type"] >= 0]
    benign = (known["attack_type"] == 0).sum()
    attack = (known["attack_type"] > 0).sum()
    print(f"Labeled messages: {len(known)} (benign={benign}, attack={attack})")
    
    return df


# =====================================================================
# STEP 2: Per-Sender Behavioral Features (from CLAIMED positions)
# =====================================================================

def compute_per_sender_features(df):
    """
    For each sender, analyze their CLAIMED trajectory to find:
    - Physics violations (impossible speeds)
    - Teleportation (sudden jumps)
    - Position patterns (constant, random, etc.)
    """
    print(f"\n{'='*60}")
    print("STEP 2: Per-Sender Features (from CLAIMED positions)")
    print("=" * 60)

    records = []

    for (sender, scenario), group in df.groupby(["sender_pseudo", "scenario"]):
        group = group.sort_values("send_time")
        attack_type = group["attack_type"].iloc[0]
        
        if len(group) < 3 or attack_type < 0:
            continue

        # ---- CLAIMED position analysis ----
        cx = group["claimed_x"].values
        cy = group["claimed_y"].values
        times = group["send_time"].values

        pos_var_x = np.var(cx)
        pos_var_y = np.var(cy)
        pos_variance = pos_var_x + pos_var_y
        pos_x_range = np.ptp(cx)
        pos_y_range = np.ptp(cy)

        # Is position constant? (Type 1 attack = constant position)
        is_constant_pos = 1 if (pos_x_range < 0.01 and pos_y_range < 0.01) else 0

        # ---- Physics violation: implied speed from position changes ----
        dt = np.diff(times)
        dt = np.where(dt < 0.001, 0.001, dt)  # avoid div by zero
        dx = np.diff(cx)
        dy = np.diff(cy)
        dist = np.sqrt(dx**2 + dy**2)
        implied_speed = dist / dt

        implied_speed_mean = np.mean(implied_speed) if len(implied_speed) > 0 else 0
        implied_speed_max = np.max(implied_speed) if len(implied_speed) > 0 else 0
        implied_speed_var = np.var(implied_speed) if len(implied_speed) > 0 else 0
        implied_speed_median = np.median(implied_speed) if len(implied_speed) > 0 else 0

        # Count physics violations (speed > 50 m/s = 180 km/h)
        speed_violations = np.sum(implied_speed > 50.0)
        speed_violation_rate = speed_violations / max(len(implied_speed), 1)

        # Extreme violations (speed > 200 m/s = teleportation)
        teleport_count = np.sum(implied_speed > 200.0)
        teleport_rate = teleport_count / max(len(implied_speed), 1)

        # ---- CLAIMED speed analysis ----
        claimed_speed_mag = np.sqrt(
            group["claimed_spd_x"].values**2 + group["claimed_spd_y"].values**2
        )
        claimed_speed_mean = np.mean(claimed_speed_mag)
        claimed_speed_var = np.var(claimed_speed_mag)
        claimed_speed_max = np.max(claimed_speed_mag)

        # Speed consistency: does claimed speed match position changes?
        if len(implied_speed) > 0 and len(claimed_speed_mag) > 1:
            speed_mismatch = np.abs(implied_speed - claimed_speed_mag[1:])
            speed_mismatch_mean = np.mean(speed_mismatch)
            speed_mismatch_max = np.max(speed_mismatch)
        else:
            speed_mismatch_mean = 0
            speed_mismatch_max = 0

        # ---- Heading/direction analysis ----
        headings = np.arctan2(dy, dx)
        if len(headings) > 1:
            heading_changes = np.abs(np.diff(headings))
            heading_changes = np.where(heading_changes > np.pi, 
                                       2*np.pi - heading_changes, heading_changes)
            heading_change_mean = np.mean(heading_changes)
            heading_change_max = np.max(heading_changes)
            heading_var = np.var(headings)
        else:
            heading_change_mean = 0
            heading_change_max = 0
            heading_var = 0

        # ---- Acceleration ----
        if len(implied_speed) > 1:
            accel = np.diff(implied_speed) / dt[1:]
            accel = np.where(np.isfinite(accel), accel, 0)
            accel_mean = np.mean(np.abs(accel))
            accel_max = np.max(np.abs(accel))
            accel_var = np.var(accel)
        else:
            accel_mean = 0
            accel_max = 0
            accel_var = 0

        # ---- Temporal features ----
        msg_count = len(group)
        time_span = times[-1] - times[0] if len(times) > 1 else 0
        msg_rate = msg_count / max(time_span, 0.01)
        
        time_gaps = dt
        time_gap_mean = np.mean(time_gaps) if len(time_gaps) > 0 else 0
        time_gap_var = np.var(time_gaps) if len(time_gaps) > 0 else 0
        time_gap_max = np.max(time_gaps) if len(time_gaps) > 0 else 0

        # ---- RSSI features ----
        rssi_vals = group["rssi"].values
        rssi_mean = np.mean(rssi_vals)
        rssi_var = np.var(rssi_vals)
        rssi_range = np.ptp(rssi_vals)

        # ---- Position noise consistency ----
        noise_x = group["claimed_x_noise"].values
        noise_y = group["claimed_y_noise"].values
        noise_magnitude = np.mean(np.sqrt(noise_x**2 + noise_y**2))

        # How many unique receivers saw this sender
        n_receivers = group["receiver_pseudo"].nunique()

        # ---- Label ----
        label = 1 if attack_type > 0 else 0

        records.append({
            "sender_pseudo": sender,
            "scenario": scenario,
            # Position features (from CLAIMED positions)
            "pos_variance": pos_variance,
            "pos_x_range": pos_x_range,
            "pos_y_range": pos_y_range,
            "is_constant_pos": is_constant_pos,
            # Physics violations (KEY for detection)
            "implied_speed_mean": implied_speed_mean,
            "implied_speed_max": implied_speed_max,
            "implied_speed_var": implied_speed_var,
            "implied_speed_median": implied_speed_median,
            "speed_violation_rate": speed_violation_rate,
            "teleport_rate": teleport_rate,
            # Claimed speed
            "claimed_speed_mean": claimed_speed_mean,
            "claimed_speed_var": claimed_speed_var,
            "claimed_speed_max": claimed_speed_max,
            # Speed consistency (claimed vs actual movement)
            "speed_mismatch_mean": speed_mismatch_mean,
            "speed_mismatch_max": speed_mismatch_max,
            # Heading
            "heading_change_mean": heading_change_mean,
            "heading_change_max": heading_change_max,
            "heading_var": heading_var,
            # Acceleration
            "accel_mean": accel_mean,
            "accel_max": accel_max,
            "accel_var": accel_var,
            # Temporal
            "msg_count": msg_count,
            "msg_rate": msg_rate,
            "time_span": time_span,
            "time_gap_mean": time_gap_mean,
            "time_gap_var": time_gap_var,
            "time_gap_max": time_gap_max,
            # RSSI
            "rssi_mean": rssi_mean,
            "rssi_var": rssi_var,
            "rssi_range": rssi_range,
            # Other
            "noise_magnitude": noise_magnitude,
            "n_receivers": n_receivers,
            # Labels
            "attack_type": attack_type,
            "label": label,
        })

    sender_df = pd.DataFrame(records)
    sender_df = sender_df.replace([np.inf, -np.inf], np.nan).fillna(0)

    print(f"Per-sender features: {len(sender_df)} senders")
    print(f"  Benign:  {(sender_df['label'] == 0).sum()}")
    print(f"  Attack:  {(sender_df['label'] == 1).sum()}")
    for at in sorted(sender_df["attack_type"].unique()):
        n = (sender_df["attack_type"] == at).sum()
        print(f"    Type {at:2d}: {n}")

    return sender_df


# =====================================================================
# STEP 3: Cross-Sender Similarity (THE Sybil signal)
# =====================================================================

def compute_cross_sender_features(df, sender_df):
    """
    Sybil = multiple IDs that behave like ONE vehicle.
    For each sender, compute how similar they are to other senders:
    - Trajectory correlation
    - Position overlap rate
    - Speed correlation
    """
    print(f"\n{'='*60}")
    print("STEP 3: Cross-Sender Similarity Features")
    print("=" * 60)

    # For each sender in each scenario, compute summary trajectory
    sender_trajectories = {}
    for (sender, scenario), group in df.groupby(["sender_pseudo", "scenario"]):
        group = group.sort_values("send_time")
        if len(group) < 3:
            continue
        
        times = group["send_time"].values
        xs = group["claimed_x"].values
        ys = group["claimed_y"].values
        
        # Resample to fixed time grid for comparison
        t_min, t_max = times[0], times[-1]
        if t_max - t_min < 1:
            continue
            
        sender_trajectories[(sender, scenario)] = {
            "times": times,
            "xs": xs,
            "ys": ys,
            "mean_x": np.mean(xs),
            "mean_y": np.mean(ys),
            "speed_mean": np.mean(np.sqrt(np.diff(xs)**2 + np.diff(ys)**2) / 
                                   np.maximum(np.diff(times), 0.001)),
        }

    print(f"Trajectories computed for {len(sender_trajectories)} senders")

    # For each sender, find similarity to nearest neighbors in same scenario
    similarity_records = {}

    scenarios = set(s for (_, s) in sender_trajectories.keys())
    
    for scenario in scenarios:
        senders_in_scenario = [
            (s, sc) for (s, sc) in sender_trajectories.keys() if sc == scenario
        ]
        
        if len(senders_in_scenario) < 2:
            continue

        for key_i in senders_in_scenario:
            traj_i = sender_trajectories[key_i]
            
            min_dist = float("inf")
            max_overlap = 0
            max_speed_sim = 0
            n_close_neighbors = 0
            
            for key_j in senders_in_scenario:
                if key_i == key_j:
                    continue
                traj_j = sender_trajectories[key_j]
                
                # Mean position distance
                mean_dist = np.sqrt(
                    (traj_i["mean_x"] - traj_j["mean_x"])**2 +
                    (traj_i["mean_y"] - traj_j["mean_y"])**2
                )
                
                if mean_dist < min_dist:
                    min_dist = mean_dist
                
                # Close neighbor (within 50m average)
                if mean_dist < 50:
                    n_close_neighbors += 1

                # Position overlap: find time-overlapping portions
                t_overlap_start = max(traj_i["times"][0], traj_j["times"][0])
                t_overlap_end = min(traj_i["times"][-1], traj_j["times"][-1])
                
                if t_overlap_end > t_overlap_start:
                    # Sample positions at overlapping times
                    mask_i = (traj_i["times"] >= t_overlap_start) & (traj_i["times"] <= t_overlap_end)
                    mask_j = (traj_j["times"] >= t_overlap_start) & (traj_j["times"] <= t_overlap_end)
                    
                    if np.sum(mask_i) > 2 and np.sum(mask_j) > 2:
                        # Use nearest-time matching
                        xi = traj_i["xs"][mask_i]
                        yi = traj_i["ys"][mask_i]
                        xj = traj_j["xs"][mask_j]
                        yj = traj_j["ys"][mask_j]
                        
                        # Take min length for comparison
                        n = min(len(xi), len(xj))
                        if n > 2:
                            xi, yi = xi[:n], yi[:n]
                            xj, yj = xj[:n], yj[:n]
                            
                            # Position distances at each time step
                            dists = np.sqrt((xi - xj)**2 + (yi - yj)**2)
                            overlap = np.mean(dists < 10)  # within 10m
                            if overlap > max_overlap:
                                max_overlap = overlap
                            
                            # Trajectory correlation
                            try:
                                corr_x, _ = pearsonr(xi, xj)
                                corr_y, _ = pearsonr(yi, yj)
                                speed_sim = (abs(corr_x) + abs(corr_y)) / 2
                                if np.isfinite(speed_sim) and speed_sim > max_speed_sim:
                                    max_speed_sim = speed_sim
                            except:
                                pass

                # Speed similarity
                speed_diff = abs(traj_i["speed_mean"] - traj_j["speed_mean"])
                if speed_diff < 2.0:
                    pass  # similar speed

            similarity_records[key_i] = {
                "min_neighbor_dist": min_dist if min_dist != float("inf") else 999,
                "max_position_overlap": max_overlap,
                "max_trajectory_corr": max_speed_sim,
                "n_close_neighbors": n_close_neighbors,
            }

    # Merge into sender_df
    new_cols = {
        "min_neighbor_dist": [],
        "max_position_overlap": [],
        "max_trajectory_corr": [],
        "n_close_neighbors": [],
    }
    
    for _, row in sender_df.iterrows():
        key = (row["sender_pseudo"], row["scenario"])
        sim = similarity_records.get(key, {})
        new_cols["min_neighbor_dist"].append(sim.get("min_neighbor_dist", 999))
        new_cols["max_position_overlap"].append(sim.get("max_position_overlap", 0))
        new_cols["max_trajectory_corr"].append(sim.get("max_trajectory_corr", 0))
        new_cols["n_close_neighbors"].append(sim.get("n_close_neighbors", 0))

    for col, vals in new_cols.items():
        sender_df[col] = vals

    print(f"Cross-sender features added for {len(similarity_records)} senders")
    
    return sender_df


# =====================================================================
# STEP 3.5: DBSCAN Sybil Identity Clustering (TRUE Sybil Detection)
# =====================================================================

def cluster_sybil_identities(df, sender_df):
    """
    TRUE Sybil Detection: Find multiple IDs controlled by the SAME attacker.
    
    Uses DBSCAN to cluster senders with similar trajectories:
    - Same path → same trajectory shape
    - Same speed → same velocity profile
    - Same time → active simultaneously
    
    Result: Cluster {101, 205, 309} → SAME attacker (Sybil group)
    """
    print(f"\n{'='*60}")
    print("STEP 3.5: DBSCAN Sybil Identity Clustering")
    print("  'Which IDs are actually the SAME physical vehicle?'")
    print("=" * 60)

    # Build per-sender trajectory summaries per scenario
    sender_summaries = {}
    for (sender, scenario), group in df.groupby(["sender_pseudo", "scenario"]):
        group = group.sort_values("send_time")
        if len(group) < 3:
            continue
        
        times = group["send_time"].values
        xs = group["claimed_x"].values
        ys = group["claimed_y"].values
        dt = np.maximum(np.diff(times), 0.001)
        dist = np.sqrt(np.diff(xs)**2 + np.diff(ys)**2)
        speeds = dist / dt
        
        sender_summaries[(sender, scenario)] = {
            "mean_x": np.mean(xs),
            "mean_y": np.mean(ys),
            "std_x": np.std(xs),
            "std_y": np.std(ys),
            "mean_speed": np.mean(speeds) if len(speeds) > 0 else 0,
            "speed_var": np.var(speeds) if len(speeds) > 0 else 0,
            "heading": np.mean(np.arctan2(np.diff(ys), np.diff(xs))),
            "t_start": times[0],
            "t_end": times[-1],
            "n_msgs": len(group),
        }

    # Run DBSCAN per scenario
    all_clusters = {}
    total_sybil_clusters = 0
    total_sybil_ids = 0

    scenarios = set(sc for (_, sc) in sender_summaries.keys())
    
    for scenario in sorted(scenarios):
        keys = [(s, sc) for (s, sc) in sender_summaries.keys() if sc == scenario]
        if len(keys) < 2:
            continue

        # Build feature matrix for all senders in this scenario
        feature_names = ["mean_x", "mean_y", "std_x", "std_y", "mean_speed", "speed_var", "heading"]
        feat_matrix = np.array([
            [sender_summaries[k][f] for f in feature_names]
            for k in keys
        ])

        # Standardize
        scaler = StandardScaler()
        feat_scaled = scaler.fit_transform(feat_matrix)

        # DBSCAN: eps controls how "close" IDs need to be to be same vehicle
        # min_samples=2 means at least 2 IDs needed for a Sybil cluster
        dbscan = DBSCAN(eps=1.5, min_samples=2, metric="euclidean")
        labels = dbscan.fit_predict(feat_scaled)

        # Analyze clusters
        unique_labels = set(labels)
        unique_labels.discard(-1)  # -1 = noise (no cluster)

        for cluster_id in unique_labels:
            cluster_members = [keys[i] for i, l in enumerate(labels) if l == cluster_id]
            if len(cluster_members) >= 2:
                total_sybil_clusters += 1
                total_sybil_ids += len(cluster_members)
                
                member_pseudos = [k[0] for k in cluster_members]
                # Check if this cluster contains known attackers
                atk_types_in_cluster = set()
                for k in cluster_members:
                    row = sender_df[
                        (sender_df["sender_pseudo"] == k[0]) & 
                        (sender_df["scenario"] == k[1])
                    ]
                    if not row.empty:
                        atk_types_in_cluster.add(int(row["attack_type"].iloc[0]))
                
                has_attacker = any(a > 0 for a in atk_types_in_cluster)
                marker = " <-- SYBIL" if has_attacker else ""
                print(f"  Cluster {total_sybil_clusters}: IDs={member_pseudos}, "
                      f"attacks={atk_types_in_cluster}{marker}")

        # Store cluster assignments
        for i, key in enumerate(keys):
            cluster_label = int(labels[i])
            cluster_size = sum(1 for l in labels if l == cluster_label) if cluster_label >= 0 else 1
            all_clusters[key] = {
                "sybil_cluster_id": cluster_label,
                "sybil_cluster_size": cluster_size,
                "is_in_sybil_cluster": 1 if (cluster_label >= 0 and cluster_size >= 2) else 0,
            }

    # Merge into sender_df
    sybil_cols = {"sybil_cluster_size": [], "is_in_sybil_cluster": [], "sybil_cluster_id": []}
    for _, row in sender_df.iterrows():
        key = (row["sender_pseudo"], row["scenario"])
        cl = all_clusters.get(key, {})
        sybil_cols["sybil_cluster_size"].append(cl.get("sybil_cluster_size", 1))
        sybil_cols["is_in_sybil_cluster"].append(cl.get("is_in_sybil_cluster", 0))
        sybil_cols["sybil_cluster_id"].append(cl.get("sybil_cluster_id", -1))

    for col, vals in sybil_cols.items():
        sender_df[col] = vals

    print(f"\n  Summary:")
    print(f"    Sybil clusters found: {total_sybil_clusters}")
    print(f"    IDs in Sybil clusters: {total_sybil_ids}")
    print(f"    Senders flagged as Sybil: {(sender_df['is_in_sybil_cluster'] == 1).sum()}")

    return sender_df


# =====================================================================
# STEP 4: Analyze Feature Separability
# =====================================================================

def analyze_features(sender_df):
    """Show how well features separate benign from attack."""
    print(f"\n{'='*60}")
    print("STEP 4: Feature Separability Analysis")
    print("=" * 60)

    non_feat = ["sender_pseudo", "scenario", "attack_type", "label"]
    feat_cols = [c for c in sender_df.columns if c not in non_feat 
                 and sender_df[c].dtype in [np.float64, np.int64, float, int]]

    benign = sender_df[sender_df["label"] == 0]
    attack = sender_df[sender_df["label"] == 1]

    print(f"\n  {'Feature':35s} {'Benign':>12s} {'Attack':>12s} {'Sep':>8s}")
    print("  " + "-" * 70)

    separations = []
    for c in feat_cols:
        b_mean = benign[c].mean()
        a_mean = attack[c].mean()
        std = sender_df[c].std()
        sep = abs(a_mean - b_mean) / max(std, 0.001)
        marker = " ***" if sep > 0.3 else (" *" if sep > 0.15 else "")
        print(f"  {c:35s} {b_mean:12.4f} {a_mean:12.4f} {sep:8.3f}{marker}")
        separations.append((c, sep))

    separations.sort(key=lambda x: -x[1])
    print(f"\n  Top features by separation:")
    for c, sep in separations[:10]:
        print(f"    {c:35s} {sep:.3f}")

    good = [c for c, s in separations if s > 0.15]
    print(f"\n  Features with sep > 0.15: {len(good)}/{len(feat_cols)}")

    return sender_df


# =====================================================================
# STEP 5: Save
# =====================================================================

def save_outputs(type3_df, sender_df):
    """Save processed data to veremi_final_dataset."""
    print(f"\n{'='*60}")
    print("STEP 5: Saving to veremi_final_dataset")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Save type 3 messages
    t3_path = os.path.join(OUTPUT_DIR, "veremi_type3_messages.csv")
    type3_df.to_csv(t3_path, index=False)
    print(f"  Type 3 messages -> {t3_path} ({len(type3_df)} rows)")

    # Save sender features (this is what the model trains on)
    sender_path = os.path.join(OUTPUT_DIR, "veremi_sender_features.csv")
    sender_df.to_csv(sender_path, index=False)
    print(f"  Sender features -> {sender_path} ({len(sender_df)} rows)")


# =====================================================================
# MAIN
# =====================================================================

def main():
    print("=" * 60)
    print("  VeReMi Sybil Detection — Correct Pipeline")
    print("  Using Type 3 (CLAIMED positions where lies happen)")
    print("=" * 60)

    start = time.time()

    # Step 1: Parse Type 3 messages
    type3_df = parse_type3_from_all_scenarios()
    if type3_df.empty:
        print("[FATAL] No data!")
        sys.exit(1)

    # Step 2: Per-sender features from CLAIMED positions
    sender_df = compute_per_sender_features(type3_df)
    if sender_df.empty:
        print("[FATAL] No sender features!")
        sys.exit(1)

    # Step 3: Cross-sender similarity (THE Sybil signal)
    sender_df = compute_cross_sender_features(type3_df, sender_df)

    # Step 3.5: DBSCAN Identity Clustering (TRUE Sybil detection)
    sender_df = cluster_sybil_identities(type3_df, sender_df)

    # Step 4: Analyze
    sender_df = analyze_features(sender_df)

    # Step 5: Save
    save_outputs(type3_df, sender_df)

    elapsed = time.time() - start
    print(f"\n{'='*60}")
    print(f"  COMPLETE in {elapsed:.1f}s")
    print(f"  Senders:   {len(sender_df)}")
    print(f"  Benign:    {(sender_df['label'] == 0).sum()}")
    print(f"  Attack:    {(sender_df['label'] == 1).sum()}")
    print(f"  Features:  {len([c for c in sender_df.columns if c not in ['sender_pseudo','scenario','attack_type','label']])}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
