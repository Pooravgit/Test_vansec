#!/usr/bin/env python3
"""
Download Original VeReMi Dataset from GitHub Releases.

Downloads .tgz archives containing raw JSON message logs with sender IDs,
extracts them, parses ground truth + messages, and builds a per-sender
behavioral feature CSV for Sybil detection.

Output: data/veremi_final_dataset/veremi_original_messages.csv
        data/veremi_final_dataset/veremi_sender_features.csv
"""

import os
import sys
import json
import tarfile
import urllib.request
import glob
import time
import numpy as np
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_URL = "https://github.com/VeReMi-dataset/VeReMi/releases/download/v1.0/"

# We download a representative subset covering ALL attack types.
# Attack types: 1=ConstPos, 2=ConstPosOffset, 4=RandomPos, 8=RandomPosOffset, 16=EventualStop
# Format: (filename, repetition, density_level, attacker_type, attacker_density)
FILES_TO_DOWNLOAD = [
    # Attack type 1 (Constant Position) — density 3, attacker density 0.3
    ("veins_maat.uc1.14505212.180205_165444.tgz", 0, 3, 1, 0.3),
    ("veins_maat.uc1.14505213.180205_165444.tgz", 1, 3, 1, 0.3),
    # Attack type 2 (Constant Position Offset) — density 3, attacker density 0.3
    ("veins_maat.uc1.14505268.180205_170055.tgz", 0, 3, 2, 0.3),
    ("veins_maat.uc1.14505270.180205_170055.tgz", 1, 3, 2, 0.3),
    # Attack type 4 (Random Position) — density 3, attacker density 0.3
    ("veins_maat.uc1.14505410.180205_171632.tgz", 0, 3, 4, 0.3),
    ("veins_maat.uc1.14505420.180205_171840.tgz", 1, 3, 4, 0.3),
    # Attack type 8 (Random Position Offset) — density 3, attacker density 0.3
    ("veins_maat.uc1.14505565.180205_174922.tgz", 0, 3, 8, 0.3),
    ("veins_maat.uc1.14505567.180205_174926.tgz", 1, 3, 8, 0.3),
    # Attack type 16 (Eventual Stop) — density 3, attacker density 0.3
    ("veins_maat.uc1.14505967.180205_194248.tgz", 0, 3, 16, 0.3),
    ("veins_maat.uc1.14505969.180205_194456.tgz", 1, 3, 16, 0.3),
]

OUTPUT_DIR = os.path.join("data", "veremi_final_dataset")
RAW_DIR = os.path.join(OUTPUT_DIR, "raw_tgz")
EXTRACT_DIR = os.path.join(OUTPUT_DIR, "extracted")


# ---------------------------------------------------------------------------
# Step 1: Download .tgz files
# ---------------------------------------------------------------------------

def download_file(url, dest_path):
    """Download a file with progress reporting."""
    if os.path.exists(dest_path):
        print(f"  [SKIP] Already downloaded: {os.path.basename(dest_path)}")
        return True

    print(f"  [DOWN] Downloading {os.path.basename(dest_path)}...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as response:
            total = int(response.headers.get("Content-Length", 0))
            downloaded = 0
            chunk_size = 1024 * 256  # 256KB chunks

            with open(dest_path, "wb") as f:
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)

                    if total > 0:
                        pct = downloaded / total * 100
                        mb = downloaded / (1024 * 1024)
                        total_mb = total / (1024 * 1024)
                        print(f"\r    {mb:.1f}/{total_mb:.1f} MB ({pct:.0f}%)", end="", flush=True)

            print(f"\r    Done: {downloaded / (1024*1024):.1f} MB          ")
        return True
    except Exception as e:
        print(f"\n  [ERROR] Failed to download: {e}")
        if os.path.exists(dest_path):
            os.remove(dest_path)
        return False


def download_all():
    """Download all selected VeReMi .tgz files."""
    os.makedirs(RAW_DIR, exist_ok=True)

    print("=" * 60)
    print("STEP 1: Downloading Original VeReMi Dataset")
    print(f"  Files: {len(FILES_TO_DOWNLOAD)} archives")
    print(f"  Dest:  {RAW_DIR}")
    print("=" * 60)

    success = 0
    for fname, rep, density, atk_type, atk_density in FILES_TO_DOWNLOAD:
        url = BASE_URL + fname
        dest = os.path.join(RAW_DIR, fname)
        if download_file(url, dest):
            success += 1
        time.sleep(0.5)  # Be gentle with GitHub

    print(f"\n[OK] Downloaded {success}/{len(FILES_TO_DOWNLOAD)} files")
    return success > 0


# ---------------------------------------------------------------------------
# Step 2: Extract .tgz archives
# ---------------------------------------------------------------------------

def extract_all():
    """Extract all downloaded .tgz files."""
    os.makedirs(EXTRACT_DIR, exist_ok=True)

    print("\n" + "=" * 60)
    print("STEP 2: Extracting Archives")
    print("=" * 60)

    tgz_files = glob.glob(os.path.join(RAW_DIR, "*.tgz"))
    for tgz_path in tgz_files:
        name = os.path.basename(tgz_path).replace(".tgz", "")
        dest = os.path.join(EXTRACT_DIR, name)

        if os.path.exists(dest) and len(os.listdir(dest)) > 0:
            print(f"  [SKIP] Already extracted: {name}")
            continue

        print(f"  [EXT] Extracting {name}...")
        try:
            with tarfile.open(tgz_path, "r:gz") as tar:
                tar.extractall(path=dest)
            print(f"    Extracted to {dest}")
        except Exception as e:
            print(f"    [ERROR] {e}")

    print(f"[OK] Extraction complete")


# ---------------------------------------------------------------------------
# Step 3: Parse JSON message logs
# ---------------------------------------------------------------------------

def find_json_dirs(extract_dir):
    """
    Find all pairs of (ground_truth_dir, message_dir) within extracted data.
    VeReMi structure: each run has JSONlog/ (messages) and GroundTruthJSONlog/ (truth).
    """
    pairs = []
    for root, dirs, files in os.walk(extract_dir):
        # Look for directories that might contain JSON log files
        json_files = [f for f in files if f.endswith(".json")]
        if json_files:
            # Check if this is a ground truth or message directory
            parent = os.path.basename(root)
            if "ground" in parent.lower() or "truth" in parent.lower():
                continue  # We'll pair this with its sibling
            pairs.append(root)

    return pairs


def load_ground_truth(gt_dir):
    """
    Load ground truth from a directory of JSON files.
    Each JSON file maps sender IDs to attack types.
    """
    ground_truth = {}
    if not os.path.exists(gt_dir):
        return ground_truth

    for f in Path(gt_dir).glob("*.json"):
        try:
            with open(f, "r") as fh:
                data = json.load(fh)

            if isinstance(data, dict):
                for sender_id, attack_type in data.items():
                    try:
                        ground_truth[int(sender_id)] = int(attack_type)
                    except (ValueError, TypeError):
                        pass
            elif isinstance(data, list):
                for item in data:
                    if isinstance(item, dict):
                        sid = item.get("sender", item.get("senderId", item.get("id")))
                        atype = item.get("attackType", item.get("attack", item.get("type", 0)))
                        if sid is not None:
                            ground_truth[int(sid)] = int(atype)
        except (json.JSONDecodeError, Exception) as e:
            continue

    return ground_truth


def parse_single_json(filepath, ground_truth, scenario_meta):
    """
    Parse a single JSON message log file.

    Each file can be:
    1. A list of message objects
    2. A single message object
    3. A dict with a 'messages' key containing a list

    We extract sender ID, position, speed, RSSI, timestamps.
    """
    records = []

    try:
        with open(filepath, "r") as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, Exception):
        return records

    # Determine the receiver from filename (e.g., "1_2.json" -> receiver=2)
    stem = Path(filepath).stem
    parts = stem.split("_")
    receiver_id = None
    if len(parts) >= 2:
        try:
            receiver_id = int(parts[-1])
        except ValueError:
            pass

    # Normalize to list of messages
    messages = []
    if isinstance(data, list):
        messages = data
    elif isinstance(data, dict):
        if "messages" in data:
            messages = data["messages"]
        elif "type" in data or "sender" in data or "rcvTime" in data:
            messages = [data]  # Single message
        else:
            # Could be ground truth format — skip
            return records

    for msg in messages:
        if not isinstance(msg, dict):
            continue

        sender = msg.get("sender", msg.get("senderId"))
        if sender is None:
            continue

        sender = int(sender)

        # Extract position (may be list or separate fields)
        pos = msg.get("pos", [0, 0, 0])
        if isinstance(pos, list) and len(pos) >= 2:
            pos_x, pos_y = pos[0], pos[1]
        else:
            pos_x = msg.get("pos_x", msg.get("pos_0", 0))
            pos_y = msg.get("pos_y", msg.get("pos_1", 0))

        # Extract noisy position
        pos_noise = msg.get("pos_noise", msg.get("posNoise", pos))
        if isinstance(pos_noise, list) and len(pos_noise) >= 2:
            pos_noise_x, pos_noise_y = pos_noise[0], pos_noise[1]
        else:
            pos_noise_x = msg.get("pos_noise_x", pos_x)
            pos_noise_y = msg.get("pos_noise_y", pos_y)

        # Extract speed
        spd = msg.get("spd", [0, 0, 0])
        if isinstance(spd, list) and len(spd) >= 2:
            spd_x, spd_y = spd[0], spd[1]
        else:
            spd_x = msg.get("spd_x", msg.get("spd_0", 0))
            spd_y = msg.get("spd_y", msg.get("spd_1", 0))

        # Extract noisy speed
        spd_noise = msg.get("spd_noise", msg.get("spdNoise", spd))
        if isinstance(spd_noise, list) and len(spd_noise) >= 2:
            spd_noise_x, spd_noise_y = spd_noise[0], spd_noise[1]
        else:
            spd_noise_x = msg.get("spd_noise_x", spd_x)
            spd_noise_y = msg.get("spd_noise_y", spd_y)

        record = {
            "sender_id": sender,
            "senderPseudo": msg.get("senderPseudo", msg.get("senderPseudonym", sender)),
            "receiver_id": receiver_id,
            "rcv_time": msg.get("rcvTime", msg.get("rcv_time", 0)),
            "send_time": msg.get("sendTime", msg.get("send_time", 0)),
            "pos_x": float(pos_x),
            "pos_y": float(pos_y),
            "pos_noise_x": float(pos_noise_x),
            "pos_noise_y": float(pos_noise_y),
            "spd_x": float(spd_x),
            "spd_y": float(spd_y),
            "spd_noise_x": float(spd_noise_x),
            "spd_noise_y": float(spd_noise_y),
            "rssi": msg.get("rssi", msg.get("RSSI", -70.0)),
            "attack_type": ground_truth.get(sender, 0),
            "scenario_attack_type": scenario_meta.get("attack_type", -1),
            "scenario_density": scenario_meta.get("density", -1),
            "scenario_atk_density": scenario_meta.get("atk_density", -1),
            "repetition": scenario_meta.get("repetition", -1),
        }
        records.append(record)

    return records


def parse_all_extracted():
    """
    Walk through all extracted directories and parse JSON message logs.
    Returns a DataFrame of all messages with sender IDs and attack labels.
    """
    print("\n" + "=" * 60)
    print("STEP 3: Parsing JSON Message Logs")
    print("=" * 60)

    all_records = []
    extracted_dirs = glob.glob(os.path.join(EXTRACT_DIR, "*"))

    # Map filenames back to metadata
    meta_map = {}
    for fname, rep, density, atk_type, atk_density in FILES_TO_DOWNLOAD:
        key = fname.replace(".tgz", "")
        meta_map[key] = {
            "repetition": rep,
            "density": density,
            "attack_type": atk_type,
            "atk_density": atk_density,
        }

    for ex_dir in sorted(extracted_dirs):
        dir_name = os.path.basename(ex_dir)
        scenario_meta = meta_map.get(dir_name, {})

        print(f"\n  Processing: {dir_name}")
        print(f"    Attack type: {scenario_meta.get('attack_type', '?')}, "
              f"Density: {scenario_meta.get('density', '?')}, "
              f"Atk density: {scenario_meta.get('atk_density', '?')}")

        # Find ground truth directory
        gt_dir = None
        msg_dir = None

        for root, dirs, files in os.walk(ex_dir):
            for d in dirs:
                full = os.path.join(root, d)
                dl = d.lower()
                if "groundtruth" in dl or "ground_truth" in dl or "0_" in d:
                    gt_dir = full
                elif "jsonlog" in dl or "json" in dl or "trace" in dl:
                    if gt_dir is None or full != gt_dir:
                        msg_dir = full

        # If we didn't find explicit dirs, look for JSON files directly
        if msg_dir is None:
            for root, dirs, files in os.walk(ex_dir):
                json_files = [f for f in files if f.endswith(".json")]
                if json_files and gt_dir != root:
                    msg_dir = root
                    break

        if msg_dir is None:
            # List what we found for debugging
            print(f"    [WARN] No message directory found. Contents:")
            for root, dirs, files in os.walk(ex_dir):
                rel = os.path.relpath(root, ex_dir)
                print(f"      {rel}/  ({len(files)} files, {len(dirs)} subdirs)")
                for f in files[:5]:
                    print(f"        - {f}")
            continue

        # Load ground truth
        ground_truth = {}
        if gt_dir:
            ground_truth = load_ground_truth(gt_dir)
            print(f"    Ground truth: {len(ground_truth)} sender entries")
            # Show attack type distribution
            if ground_truth:
                atk_counts = {}
                for sid, atype in ground_truth.items():
                    atk_counts[atype] = atk_counts.get(atype, 0) + 1
                print(f"    Attack distribution: {atk_counts}")
        else:
            print(f"    [WARN] No ground truth directory found")

        # Parse all JSON message files
        json_files = list(Path(msg_dir).glob("*.json"))
        print(f"    Message files: {len(json_files)}")

        file_count = 0
        for jf in json_files:
            records = parse_single_json(str(jf), ground_truth, scenario_meta)
            all_records.extend(records)
            file_count += 1

            if file_count % 50 == 0:
                print(f"      Parsed {file_count}/{len(json_files)} files, "
                      f"{len(all_records)} total messages...")

        print(f"    Parsed {file_count} files → {len(all_records)} total messages")

    if not all_records:
        print("\n[ERROR] No messages were parsed! Check the archive structure.")
        return pd.DataFrame()

    df = pd.DataFrame(all_records)
    print(f"\n[OK] Total messages parsed: {len(df)}")
    print(f"  Unique senders: {df['sender_id'].nunique()}")
    print(f"  Attack type distribution:")
    print(df['attack_type'].value_counts().to_string())

    return df


# ---------------------------------------------------------------------------
# Step 4: Build per-sender behavioral features
# ---------------------------------------------------------------------------

def compute_sender_features(df):
    """
    Group by sender_id and compute behavioral features across all
    messages from that sender. This is the KEY difference from the
    per-message approach that was failing.
    """
    print("\n" + "=" * 60)
    print("STEP 4: Computing Per-Sender Behavioral Features")
    print("=" * 60)

    records = []

    for sender_id, group in df.groupby("sender_id"):
        group = group.sort_values("send_time")

        if len(group) < 3:
            continue

        # ---- Position features ----
        pos_x_var = group["pos_x"].var()
        pos_y_var = group["pos_y"].var()
        pos_variance = pos_x_var + pos_y_var

        # Position range
        pos_x_range = group["pos_x"].max() - group["pos_x"].min()
        pos_y_range = group["pos_y"].max() - group["pos_y"].min()

        # Noise vs claimed position difference
        pos_noise_diff_x = (group["pos_noise_x"] - group["pos_x"]).abs().mean()
        pos_noise_diff_y = (group["pos_noise_y"] - group["pos_y"]).abs().mean()

        # ---- Movement physics plausibility ----
        dt = group["send_time"].diff().fillna(0.1).clip(lower=0.01)
        dx = group["pos_x"].diff().fillna(0)
        dy = group["pos_y"].diff().fillna(0)
        dist = (dx**2 + dy**2)**0.5
        implied_speed = dist / dt

        # Compare implied speed to claimed speed
        claimed_speed = (group["spd_x"]**2 + group["spd_y"]**2)**0.5
        speed_mag_mean = claimed_speed.mean()
        speed_mag_var = claimed_speed.var()

        # Impossible jumps (implied speed > 50 m/s = 180 km/h, way too fast)
        max_possible = claimed_speed * dt * 1.5  # 50% tolerance
        impossible_jumps = (dist > max_possible.clip(lower=1.0)).sum() / max(len(group), 1)

        # Speed consistency (noise vs claimed)
        spd_noise_diff_x = (group["spd_noise_x"] - group["spd_x"]).abs().mean()
        spd_noise_diff_y = (group["spd_noise_y"] - group["spd_y"]).abs().mean()

        # ---- RSSI features ----
        rssi_mean = group["rssi"].mean()
        rssi_var = group["rssi"].var()
        rssi_min = group["rssi"].min()
        rssi_max = group["rssi"].max()

        # ---- Temporal features ----
        msg_count = len(group)
        time_span = group["send_time"].max() - group["send_time"].min()
        msg_rate = msg_count / max(time_span, 0.1)

        # Time gaps
        time_gaps = dt.values[1:]  # skip first NaN-filled
        time_gap_mean = np.mean(time_gaps) if len(time_gaps) > 0 else 0
        time_gap_var = np.var(time_gaps) if len(time_gaps) > 0 else 0

        # ---- Direction changes ----
        headings = np.arctan2(dy.values[1:], dx.values[1:])
        heading_changes = np.abs(np.diff(headings))
        heading_change_mean = np.mean(heading_changes) if len(heading_changes) > 0 else 0

        # ---- Implied speed statistics ----
        implied_speed_mean = implied_speed.mean()
        implied_speed_var = implied_speed.var()
        implied_speed_max = implied_speed.max()

        # Speed difference (implied vs claimed)
        speed_discrepancy = (implied_speed - claimed_speed).abs().mean()

        # Label: any attack type != 0 is malicious
        attack_type = group["attack_type"].iloc[0]
        label = 1 if attack_type != 0 else 0

        records.append({
            "sender_id": sender_id,
            # Position features
            "pos_variance": pos_variance,
            "pos_x_range": pos_x_range,
            "pos_y_range": pos_y_range,
            "pos_noise_diff_mean": (pos_noise_diff_x + pos_noise_diff_y) / 2,
            # Speed features
            "speed_mean": speed_mag_mean,
            "speed_variance": speed_mag_var,
            "spd_noise_diff_mean": (spd_noise_diff_x + spd_noise_diff_y) / 2,
            # Physics plausibility
            "impossible_jumps_rate": impossible_jumps,
            "implied_speed_mean": implied_speed_mean,
            "implied_speed_var": implied_speed_var,
            "implied_speed_max": implied_speed_max,
            "speed_discrepancy": speed_discrepancy,
            # RSSI features
            "rssi_mean": rssi_mean,
            "rssi_var": rssi_var,
            "rssi_range": rssi_max - rssi_min,
            # Temporal features
            "msg_count": msg_count,
            "msg_rate": msg_rate,
            "time_span": time_span,
            "time_gap_mean": time_gap_mean,
            "time_gap_var": time_gap_var,
            # Heading features
            "heading_change_mean": heading_change_mean,
            # Attack metadata
            "attack_type": attack_type,
            "label": label,
        })

    result_df = pd.DataFrame(records)

    print(f"\n[OK] Per-sender features computed for {len(result_df)} senders")
    print(f"  Benign: {(result_df['label'] == 0).sum()}")
    print(f"  Attack: {(result_df['label'] == 1).sum()}")
    print(f"\n  Attack type breakdown:")
    print(result_df['attack_type'].value_counts().to_string())

    return result_df


# ---------------------------------------------------------------------------
# Step 5: Save outputs
# ---------------------------------------------------------------------------

def save_outputs(msg_df, sender_df):
    """Save both message-level and sender-level DataFrames."""
    print("\n" + "=" * 60)
    print("STEP 5: Saving Processed Data")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    msg_path = os.path.join(OUTPUT_DIR, "veremi_original_messages.csv")
    sender_path = os.path.join(OUTPUT_DIR, "veremi_sender_features.csv")

    # Save message-level data (may be large, so we save efficiently)
    print(f"  Saving messages → {msg_path}")
    msg_df.to_csv(msg_path, index=False)
    print(f"    {len(msg_df)} rows, {msg_df.shape[1]} columns")

    # Save sender-level features
    print(f"  Saving sender features → {sender_path}")
    sender_df.to_csv(sender_path, index=False)
    print(f"    {len(sender_df)} rows, {sender_df.shape[1]} columns")

    print(f"\n[OK] Data saved to {OUTPUT_DIR}/")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  VeReMi Original Dataset — Download & Process")
    print("  (For Sybil Detection with Sender ID Tracking)")
    print("=" * 60)
    start = time.time()

    # Step 1: Download
    if not download_all():
        print("[FATAL] No files downloaded. Check your internet connection.")
        sys.exit(1)

    # Step 2: Extract
    extract_all()

    # Step 3: Parse
    msg_df = parse_all_extracted()
    if msg_df.empty:
        print("[FATAL] No messages parsed. The archive structure may differ.")
        print("  Listing extracted directory contents for debugging...")
        for root, dirs, files in os.walk(EXTRACT_DIR):
            level = root.replace(EXTRACT_DIR, '').count(os.sep)
            indent = ' ' * 2 * level
            print(f'{indent}{os.path.basename(root)}/')
            if level < 3:
                subindent = ' ' * 2 * (level + 1)
                for f in files[:10]:
                    print(f'{subindent}{f}')
        sys.exit(1)

    # Step 4: Compute per-sender features
    sender_df = compute_sender_features(msg_df)

    # Step 5: Save
    save_outputs(msg_df, sender_df)

    elapsed = time.time() - start
    print(f"\n{'=' * 60}")
    print(f"  COMPLETE in {elapsed:.1f}s")
    print(f"  Messages:     {len(msg_df)}")
    print(f"  Senders:      {len(sender_df)}")
    print(f"  Benign:       {(sender_df['label'] == 0).sum()}")
    print(f"  Malicious:    {(sender_df['label'] == 1).sum()}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
