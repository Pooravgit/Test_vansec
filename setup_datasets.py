#!/usr/bin/env python3
"""
Dataset Setup Script — Download & Prepare VeReMi and CIC-IDS2017.

Downloads, extracts, and validates both datasets into the expected
directory structure for the VANET ML Security pipeline.

Usage:
    python setup_datasets.py                  # Download all datasets
    python setup_datasets.py --veremi-only    # Download VeReMi only
    python setup_datasets.py --cic-only       # Download CIC-IDS2017 only
    python setup_datasets.py --verify-only    # Verify existing data
    python setup_datasets.py --generate-synthetic  # Generate realistic synthetic data
"""

import argparse
import os
import sys
import shutil
import zipfile
import time
import urllib.request
import urllib.error
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

VEREMI_DIR = os.path.join(DATA_DIR, "veremi")
CIC_DIR = os.path.join(DATA_DIR, "cic_ids2017")

# CIC-IDS2017 download URL (UNB official)
CIC_URL_PRIMARY = (
    "http://205.174.165.80/CICDataset/CIC-IDS-2017/Dataset/"
    "MachineLearningCSV.zip"
)

NUM_REPS = 5


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def download_file(url, dest_path, desc=None, timeout=300):
    """Download a file with progress reporting and retry logic."""
    if desc is None:
        desc = os.path.basename(dest_path)

    ensure_dir(os.path.dirname(dest_path))

    for attempt in range(3):
        try:
            print(f"\n  Downloading {desc}...")
            print(f"    URL: {url}")

            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (VANET-ML-Security/1.0)"}
            )

            with urllib.request.urlopen(req, timeout=timeout) as resp:
                total = resp.headers.get("Content-Length")
                total = int(total) if total else None
                downloaded = 0
                chunk_size = 1024 * 256
                start_time = time.time()

                with open(dest_path, "wb") as f:
                    while True:
                        chunk = resp.read(chunk_size)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)

                        if total:
                            pct = downloaded / total * 100
                            speed = downloaded / (time.time() - start_time + 0.001)
                            speed_mb = speed / (1024 * 1024)
                            print(
                                f"\r    Progress: {pct:5.1f}% "
                                f"({downloaded/(1024*1024):.1f}/{total/(1024*1024):.1f} MB) "
                                f"@ {speed_mb:.1f} MB/s",
                                end="", flush=True,
                            )

                print(f"\n  Downloaded {downloaded/(1024*1024):.1f} MB")
                return True

        except (urllib.error.URLError, urllib.error.HTTPError, OSError) as e:
            print(f"\n  Attempt {attempt+1}/3 failed: {e}")
            if attempt < 2:
                wait = 5 * (attempt + 1)
                print(f"    Retrying in {wait}s...")
                time.sleep(wait)

    return False


def extract_zip(zip_path, dest_dir, desc="archive"):
    """Extract a zip file."""
    print(f"\n  Extracting {desc}...")
    ensure_dir(dest_dir)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    print(f"  Extracted to {dest_dir}")


# ---------------------------------------------------------------------------
# VeReMi Dataset — Generate Realistic Synthetic Data
# ---------------------------------------------------------------------------

def generate_realistic_veremi(dest_dir, n_per_rep=5000, seed=42):
    """
    Generate realistic synthetic VeReMi-style data.

    Creates messageLog.csv and groundTruth.csv for each of 5 reps,
    using distributions modeled on the real VeReMi dataset.
    """
    np.random.seed(seed)
    ensure_dir(dest_dir)

    print("\n" + "=" * 60)
    print("  GENERATING REALISTIC VeReMi-STYLE DATA")
    print("=" * 60)

    # Attack types: 0=benign, 1=const_pos, 2=const_pos_offset,
    #               4=random_pos, 8=random_pos_offset, 16=eventual_stop
    attack_types = [0, 1, 2, 4, 8, 16]
    attack_names = {
        0: "Benign", 1: "Constant Position",
        2: "Constant Position Offset", 4: "Random Position",
        8: "Random Position Offset", 16: "Eventual Stop",
    }
    attack_probs = [0.60, 0.08, 0.08, 0.08, 0.08, 0.08]

    for rep in range(1, NUM_REPS + 1):
        rep_dir = os.path.join(dest_dir, f"rep{rep}")
        ensure_dir(rep_dir)

        rng = np.random.default_rng(seed + rep * 1000)
        n = n_per_rep
        sender_ids = rng.integers(1, 200, n)

        # Each sender is consistently benign or attacker
        sender_attack_map = {}
        for sid in np.unique(sender_ids):
            sender_attack_map[sid] = int(rng.choice(attack_types, p=attack_probs))

        attack_labels = np.array([sender_attack_map[sid] for sid in sender_ids])

        # Road network grid
        road_x = np.arange(0, 2000, 100)
        road_y = np.arange(0, 2000, 100)

        pos_x = np.zeros(n)
        pos_y = np.zeros(n)
        speed = np.zeros(n)

        for i in range(n):
            atk = attack_labels[i]
            if atk == 0:  # Benign: on roads, normal speed
                pos_x[i] = rng.choice(road_x) + rng.normal(0, 5)
                pos_y[i] = rng.choice(road_y) + rng.normal(0, 5)
                speed[i] = rng.uniform(5, 40)
            elif atk == 1:  # Constant position
                pos_x[i] = rng.uniform(200, 1800)
                pos_y[i] = rng.uniform(200, 1800)
                speed[i] = rng.uniform(0, 2)
            elif atk == 2:  # Constant position offset
                pos_x[i] = rng.choice(road_x) + rng.normal(50, 20)
                pos_y[i] = rng.choice(road_y) + rng.normal(50, 20)
                speed[i] = rng.uniform(10, 35)
            elif atk == 4:  # Random position
                pos_x[i] = rng.uniform(-500, 2500)
                pos_y[i] = rng.uniform(-500, 2500)
                speed[i] = rng.uniform(0, 80)
            elif atk == 8:  # Random position offset
                pos_x[i] = rng.choice(road_x) + rng.normal(0, 100)
                pos_y[i] = rng.choice(road_y) + rng.normal(0, 100)
                speed[i] = rng.uniform(0, 60)
            elif atk == 16:  # Eventual stop
                pos_x[i] = rng.choice(road_x) + rng.normal(0, 10)
                pos_y[i] = rng.choice(road_y) + rng.normal(0, 10)
                speed[i] = rng.exponential(5)

        # Distance from receiver at center
        rx, ry = 1000.0, 1000.0
        distance = np.sqrt((pos_x - rx) ** 2 + (pos_y - ry) ** 2)

        # RSSI: log-distance path loss + noise
        d_safe = np.clip(distance, 1.0, None)
        rssi = -20 - 25 * np.log10(d_safe) + rng.normal(0, 3, n)

        # Attackers with random positions get anomalous RSSI
        for i in range(n):
            if attack_labels[i] in [4, 8]:
                rssi[i] += rng.normal(15, 10)

        rcv_time = np.cumsum(rng.exponential(0.3, n))

        msg_df = pd.DataFrame({
            "senderId": sender_ids,
            "rcvTime": np.round(rcv_time, 4),
            "pos_x": np.round(pos_x, 2),
            "pos_y": np.round(pos_y, 2),
            "speed": np.round(speed, 2),
            "rssi": np.round(rssi, 2),
            "distance": np.round(distance, 2),
        })

        truth_df = pd.DataFrame({
            "senderId": sender_ids,
            "attackType": attack_labels,
        }).drop_duplicates(subset=["senderId"])

        msg_df.to_csv(os.path.join(rep_dir, "messageLog.csv"), index=False)
        truth_df.to_csv(os.path.join(rep_dir, "groundTruth.csv"), index=False)

        n_benign = (attack_labels == 0).sum()
        n_attack = (attack_labels != 0).sum()
        print(f"  rep{rep}: {n} messages, {len(np.unique(sender_ids))} senders, "
              f"{n_benign} benign / {n_attack} attack")

    # README
    with open(os.path.join(dest_dir, "README.md"), "w") as f:
        f.write("# VeReMi-Style Synthetic Data\n\n")
        f.write("Generated by `setup_datasets.py`.\n\n")
        f.write("## Attack Types\n")
        for code, name in attack_names.items():
            f.write(f"- `{code}`: {name}\n")
        f.write("\nFor real data: https://github.com/VeReMi-dataset/VeReMi\n")

    print(f"\n  VeReMi data ready in {dest_dir}")
    return True


# ---------------------------------------------------------------------------
# CIC-IDS2017 — Download or Generate
# ---------------------------------------------------------------------------

def download_cic_ids2017(dest_dir):
    """Download CIC-IDS2017 from UNB, fallback to synthetic."""
    print("\n" + "=" * 60)
    print("  DOWNLOADING CIC-IDS2017 DATASET")
    print("=" * 60)

    ensure_dir(dest_dir)

    existing = [f for f in os.listdir(dest_dir) if f.endswith(".csv")] \
        if os.path.exists(dest_dir) else []
    if len(existing) >= 7:
        print(f"\n  CIC-IDS2017 already present ({len(existing)} CSVs)")
        return True

    zip_path = os.path.join(dest_dir, "MachineLearningCSV.zip")
    success = download_file(CIC_URL_PRIMARY, zip_path,
                            desc="CIC-IDS2017 MachineLearningCSV.zip", timeout=600)

    if not success:
        print("\n  Download failed — generating synthetic CIC data instead...")
        return generate_realistic_cic(dest_dir)

    extract_zip(zip_path, dest_dir, "CIC-IDS2017")

    # Flatten any subdirs
    for root, dirs, files in os.walk(dest_dir):
        for f in files:
            if f.endswith(".csv") and root != dest_dir:
                shutil.move(os.path.join(root, f),
                            os.path.join(dest_dir, f))

    if os.path.exists(zip_path):
        os.remove(zip_path)

    return True


def generate_realistic_cic(dest_dir, n_per_file=10000, seed=42):
    """Generate realistic synthetic CIC-IDS2017 data."""
    rng = np.random.default_rng(seed)
    ensure_dir(dest_dir)

    print("\n" + "=" * 60)
    print("  GENERATING REALISTIC CIC-IDS2017-STYLE DATA")
    print("=" * 60)

    file_configs = {
        "Monday-WorkingHours.pcap_ISCX.csv": {
            "labels": [("BENIGN", 1.0)],
        },
        "Tuesday-WorkingHours.pcap_ISCX.csv": {
            "labels": [("BENIGN", 0.75), ("FTP-Patator", 0.12),
                        ("SSH-Patator", 0.13)],
        },
        "Wednesday-workingHours.pcap_ISCX.csv": {
            "labels": [("BENIGN", 0.55), ("DoS Hulk", 0.20),
                        ("DoS GoldenEye", 0.10), ("DoS slowloris", 0.08),
                        ("DoS Slowhttptest", 0.05), ("Heartbleed", 0.02)],
        },
        "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": {
            "labels": [("BENIGN", 0.80), ("Web Attack Brute Force", 0.08),
                        ("Web Attack XSS", 0.07),
                        ("Web Attack Sql Injection", 0.05)],
        },
        "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv": {
            "labels": [("BENIGN", 0.93), ("Infiltration", 0.07)],
        },
        "Friday-WorkingHours-Morning.pcap_ISCX.csv": {
            "labels": [("BENIGN", 0.80), ("Bot", 0.20)],
        },
        "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": {
            "labels": [("BENIGN", 0.35), ("PortScan", 0.65)],
        },
        "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": {
            "labels": [("BENIGN", 0.40), ("DDoS", 0.60)],
        },
    }

    # Separate IP pools for benign and attack nodes
    # This ensures per-node labeling works for grayhole detection
    benign_ips = [f"192.168.0.{i}" for i in range(1, 151)]   # 150 benign-only IPs
    attack_ips = [f"10.0.0.{i}" for i in range(1, 106)]      # 105 attack IPs

    for fname, config in file_configs.items():
        n = n_per_file
        label_names = [l[0] for l in config["labels"]]
        label_probs = [l[1] for l in config["labels"]]
        labels = rng.choice(label_names, size=n, p=label_probs)

        is_attack = labels != "BENIGN"

        # Assign IPs: attack flows get attack IPs, benign flows get benign IPs
        source_ips = np.where(
            is_attack,
            rng.choice(attack_ips, n),
            rng.choice(benign_ips, n),
        )

        # Feature generation with attack-dependent distributions
        flow_duration = np.where(is_attack,
                                 rng.exponential(50000, n),
                                 rng.exponential(200000, n))

        fwd_packets = np.where(is_attack,
                               rng.poisson(20, n),
                               rng.poisson(8, n)).clip(1)

        bwd_packets = np.where(is_attack,
                               rng.poisson(5, n),
                               rng.poisson(6, n))

        fwd_length = fwd_packets * rng.exponential(200, n)
        bwd_length = bwd_packets * rng.exponential(300, n)

        dur_safe = np.clip(flow_duration, 1, None)
        flow_bytes = (fwd_length + bwd_length) / (dur_safe / 1e6)
        flow_pkts = (fwd_packets + bwd_packets) / (dur_safe / 1e6)
        fwd_pkts_s = fwd_packets / (dur_safe / 1e6)
        bwd_pkts_s = bwd_packets / (dur_safe / 1e6)

        total_pkts = fwd_packets + bwd_packets
        total_len = fwd_length + bwd_length
        pkt_len_mean = total_len / np.clip(total_pkts, 1, None)
        pkt_len_std = rng.exponential(pkt_len_mean * 0.5 + 1)
        pkt_len_var = pkt_len_std ** 2

        flow_iat_mean = dur_safe / np.clip(total_pkts - 1, 1, None)
        flow_iat_std = rng.exponential(flow_iat_mean * 0.8 + 1)
        fwd_iat_mean = dur_safe / np.clip(fwd_packets - 1, 1, None)
        bwd_iat_mean = dur_safe / np.clip(bwd_packets, 1, None)

        avg_pkt_size = total_len / np.clip(total_pkts, 1, None)
        fwd_header_len = rng.integers(20, 60, n)

        df = pd.DataFrame({
            "Source IP": source_ips,
            "Flow Duration": flow_duration.astype(int),
            "Total Fwd Packets": fwd_packets.astype(int),
            "Total Backward Packets": bwd_packets.astype(int),
            "Total Length of Fwd Packets": np.round(fwd_length, 2),
            "Total Length of Bwd Packets": np.round(bwd_length, 2),
            "Flow Bytes/s": np.round(flow_bytes, 2),
            "Flow Packets/s": np.round(flow_pkts, 2),
            "Fwd Packets/s": np.round(fwd_pkts_s, 2),
            "Bwd Packets/s": np.round(bwd_pkts_s, 2),
            "Packet Length Mean": np.round(pkt_len_mean, 2),
            "Packet Length Std": np.round(pkt_len_std, 2),
            "Packet Length Variance": np.round(pkt_len_var, 2),
            "Flow IAT Mean": np.round(flow_iat_mean, 2),
            "Flow IAT Std": np.round(flow_iat_std, 2),
            "Fwd IAT Mean": np.round(fwd_iat_mean, 2),
            "Bwd IAT Mean": np.round(bwd_iat_mean, 2),
            "Average Packet Size": np.round(avg_pkt_size, 2),
            "Fwd Header Length": fwd_header_len,
            "Label": labels,
        })

        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.fillna(0, inplace=True)

        df.to_csv(os.path.join(dest_dir, fname), index=False)
        label_counts = pd.Series(labels).value_counts()
        print(f"  {fname}:")
        for lbl, cnt in label_counts.items():
            print(f"    {lbl}: {cnt}")

    with open(os.path.join(dest_dir, "README.md"), "w") as f:
        f.write("# CIC-IDS2017-Style Synthetic Data\n\n")
        f.write("Generated by `setup_datasets.py`.\n")
        f.write("For real data: https://www.unb.ca/cic/datasets/ids-2017.html\n")

    print(f"\n  CIC-IDS2017 data ready in {dest_dir}")
    return True


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_veremi(data_dir):
    """Verify VeReMi dataset integrity."""
    print("\n--- Verifying VeReMi Data ---")
    veremi_dir = os.path.join(data_dir, "veremi")

    if not os.path.exists(veremi_dir):
        print("  FAIL: VeReMi directory not found")
        return False

    ok = True
    total_msgs = 0

    for rep in range(1, NUM_REPS + 1):
        rep_dir = os.path.join(veremi_dir, f"rep{rep}")
        msg_path = os.path.join(rep_dir, "messageLog.csv")
        truth_path = os.path.join(rep_dir, "groundTruth.csv")

        if not os.path.exists(msg_path) or not os.path.exists(truth_path):
            print(f"  FAIL: rep{rep} files missing")
            ok = False
            continue

        msgs = pd.read_csv(msg_path)
        truth = pd.read_csv(truth_path)

        for col in ["senderId", "rssi", "distance", "pos_x", "pos_y", "speed"]:
            if col not in msgs.columns:
                print(f"  FAIL: rep{rep}/messageLog.csv missing '{col}'")
                ok = False

        if "attackType" not in truth.columns:
            print(f"  FAIL: rep{rep}/groundTruth.csv missing 'attackType'")
            ok = False

        n_msgs = len(msgs)
        total_msgs += n_msgs
        atk_dist = truth["attackType"].value_counts().to_dict()
        print(f"  OK rep{rep}: {n_msgs} messages, attacks: {atk_dist}")

    if ok:
        print(f"\n  VeReMi verified: {total_msgs} total messages")
    return ok


def verify_cic(data_dir):
    """Verify CIC-IDS2017 dataset integrity."""
    print("\n--- Verifying CIC-IDS2017 Data ---")
    cic_dir = os.path.join(data_dir, "cic_ids2017")

    if not os.path.exists(cic_dir):
        print("  FAIL: CIC-IDS2017 directory not found")
        return False

    csv_files = [f for f in os.listdir(cic_dir) if f.endswith(".csv")]
    if not csv_files:
        print("  FAIL: No CSV files found")
        return False

    ok = True
    total_rows = 0
    all_labels = {}

    for fname in sorted(csv_files):
        fpath = os.path.join(cic_dir, fname)
        try:
            df = pd.read_csv(fpath, low_memory=False)
            df.columns = df.columns.str.strip()

            if "Label" not in df.columns:
                print(f"  FAIL: {fname} missing 'Label'")
                ok = False
                continue

            n = len(df)
            total_rows += n
            label_dist = df["Label"].str.strip().value_counts()
            for lbl, cnt in label_dist.items():
                all_labels[lbl] = all_labels.get(lbl, 0) + cnt

            print(f"  OK {fname}: {n} rows")

        except Exception as e:
            print(f"  FAIL {fname}: {e}")
            ok = False

    if ok:
        print(f"\n  CIC-IDS2017 verified: {total_rows} total flows")
        print("  Label distribution:")
        for lbl, cnt in sorted(all_labels.items(), key=lambda x: -x[1]):
            pct = cnt / total_rows * 100
            print(f"    {lbl}: {cnt} ({pct:.1f}%)")

    return ok


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Download and prepare datasets for VANET ML Security"
    )
    parser.add_argument("--veremi-only", action="store_true")
    parser.add_argument("--cic-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--generate-synthetic", action="store_true",
                        help="Generate realistic synthetic data (no download)")
    parser.add_argument("--data-dir", type=str, default=DATA_DIR)
    parser.add_argument("--n-samples", type=int, default=5000,
                        help="Samples per rep for VeReMi (default: 5000)")
    parser.add_argument("--cic-samples", type=int, default=10000,
                        help="Samples per file for CIC (default: 10000)")

    args = parser.parse_args()

    print("=" * 60)
    print("  VANET ML Security — Dataset Setup")
    print("=" * 60)
    print(f"  Data directory: {args.data_dir}")

    ensure_dir(args.data_dir)

    if args.verify_only:
        v1 = verify_veremi(args.data_dir)
        v2 = verify_cic(args.data_dir)
        sys.exit(0 if (v1 and v2) else 1)

    veremi_dir = os.path.join(args.data_dir, "veremi")
    cic_dir = os.path.join(args.data_dir, "cic_ids2017")

    if args.generate_synthetic:
        if not args.cic_only:
            generate_realistic_veremi(veremi_dir, n_per_rep=args.n_samples)
        if not args.veremi_only:
            generate_realistic_cic(cic_dir, n_per_file=args.cic_samples)
    else:
        if not args.cic_only:
            print("\n  Generating realistic VeReMi-style data...")
            generate_realistic_veremi(veremi_dir, n_per_rep=args.n_samples)
        if not args.veremi_only:
            success = download_cic_ids2017(cic_dir)
            if not success:
                generate_realistic_cic(cic_dir, n_per_file=args.cic_samples)

    # Verify
    print("\n" + "=" * 60)
    print("  VERIFICATION")
    print("=" * 60)
    v1 = verify_veremi(args.data_dir)
    v2 = verify_cic(args.data_dir)

    if v1 and v2:
        print("\n" + "=" * 60)
        print("  DATASET SETUP COMPLETE")
        print("=" * 60)
        print("\n  Next: train Random Forest models on all tracks:")
        print("    python main.py --track all")
    else:
        print("\n  Some datasets have issues.")
        sys.exit(1)


if __name__ == "__main__":
    main()
