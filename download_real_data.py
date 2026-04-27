#!/usr/bin/env python3
"""
Download real VeReMi and CIC-IDS2017 datasets.

VeReMi: Preprocessed balanced CSV from Zenodo (~760 MB)
CIC-IDS2017: MachineLearningCSV.zip from UNB (~500 MB)
"""

import os
import sys
import time
import shutil
import zipfile
import urllib.request
import urllib.error
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

# --- URLs ---
VEREMI_URL = "https://zenodo.org/records/14903687/files/balanced_veremi_dataset.csv?download=1"
CIC_URL = "http://205.174.165.80/CICDataset/CIC-IDS-2017/Dataset/MachineLearningCSV.zip"


def download(url, dest, desc="file", timeout=600):
    """Download with progress bar and retries."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)

    for attempt in range(3):
        try:
            print(f"\n  Downloading {desc}...")
            print(f"  URL: {url}")
            req = urllib.request.Request(url, headers={
                "User-Agent": "Mozilla/5.0 (VANET-ML/1.0)"
            })

            with urllib.request.urlopen(req, timeout=timeout) as resp:
                total = resp.headers.get("Content-Length")
                total = int(total) if total else None
                downloaded = 0
                t0 = time.time()

                with open(dest, "wb") as f:
                    while True:
                        chunk = resp.read(256 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)

                        if total:
                            pct = downloaded / total * 100
                            speed = downloaded / (time.time() - t0 + 0.001) / (1024 * 1024)
                            print(f"\r  [{pct:5.1f}%] {downloaded//(1024*1024)} / {total//(1024*1024)} MB "
                                  f"@ {speed:.1f} MB/s", end="", flush=True)
                        else:
                            print(f"\r  Downloaded {downloaded//(1024*1024)} MB", end="", flush=True)

            print(f"\n  OK: {downloaded//(1024*1024)} MB saved to {dest}")
            return True

        except Exception as e:
            print(f"\n  Attempt {attempt+1}/3 failed: {e}")
            if attempt < 2:
                time.sleep(5 * (attempt + 1))

    return False


def convert_veremi_csv(csv_path, dest_dir, n_reps=5):
    """
    Convert the Zenodo balanced_veremi_dataset.csv into rep<N> folders.

    The Zenodo CSV has columns like: rcvTime, pos_0, pos_1, AttackerType, etc.
    We map them to our pipeline's expected format.
    """
    print(f"\n  Converting VeReMi CSV to rep folders...")
    print(f"  Loading {csv_path}...")

    df = pd.read_csv(csv_path, low_memory=False)
    print(f"  Loaded {len(df)} rows, columns: {list(df.columns)}")

    # Column mapping from Zenodo to our format
    col_map = {}
    for c in df.columns:
        cl = c.lower().strip()
        if cl in ["rcvtime", "rcv_time", "receive_time", "timestamp"]:
            col_map[c] = "rcvTime"
        elif cl in ["pos_0", "posx", "pos_x", "position_x"]:
            col_map[c] = "pos_x"
        elif cl in ["pos_1", "posy", "pos_y", "position_y"]:
            col_map[c] = "pos_y"
        elif cl in ["spd_0", "speed", "spd", "velocity"]:
            col_map[c] = "speed"
        elif cl in ["attackertype", "attacker_type", "attack_type", "label"]:
            col_map[c] = "attackType"
        elif cl in ["senderid", "sender_id", "sender"]:
            col_map[c] = "senderId"

    if col_map:
        df.rename(columns=col_map, inplace=True)
        print(f"  Renamed columns: {col_map}")

    # Ensure required columns exist
    if "senderId" not in df.columns:
        # Create synthetic sender IDs based on row patterns
        df["senderId"] = (df.index % 200) + 1

    if "attackType" not in df.columns:
        # Try to find it
        for c in df.columns:
            if "attack" in c.lower() or "label" in c.lower():
                df["attackType"] = df[c]
                print(f"  Using '{c}' as attackType")
                break
        if "attackType" not in df.columns:
            print("  ERROR: No attack type column found!")
            return False

    if "speed" not in df.columns:
        # Try spd_0 or similar
        for c in df.columns:
            if "spd" in c.lower():
                df["speed"] = df[c]
                break
        if "speed" not in df.columns:
            df["speed"] = 0.0

    if "pos_x" not in df.columns:
        df["pos_x"] = 0.0
    if "pos_y" not in df.columns:
        df["pos_y"] = 0.0

    # Compute distance and RSSI if missing
    if "distance" not in df.columns:
        cx, cy = df["pos_x"].mean(), df["pos_y"].mean()
        df["distance"] = np.sqrt((df["pos_x"] - cx) ** 2 + (df["pos_y"] - cy) ** 2)

    if "rssi" not in df.columns:
        d_safe = df["distance"].clip(lower=1.0)
        df["rssi"] = -20 - 25 * np.log10(d_safe) + np.random.normal(0, 3, len(df))

    if "rcvTime" not in df.columns:
        df["rcvTime"] = np.arange(len(df), dtype=float) * 0.1

    # Split into reps
    n = len(df)
    rep_size = n // n_reps

    for rep in range(1, n_reps + 1):
        rep_dir = os.path.join(dest_dir, f"rep{rep}")
        os.makedirs(rep_dir, exist_ok=True)

        start = (rep - 1) * rep_size
        end = rep * rep_size if rep < n_reps else n
        chunk = df.iloc[start:end].copy()

        # messageLog columns
        msg_cols = ["senderId", "rcvTime", "pos_x", "pos_y", "speed", "rssi", "distance"]
        available_msg = [c for c in msg_cols if c in chunk.columns]
        msg_df = chunk[available_msg]

        # groundTruth columns
        truth_df = chunk[["senderId", "attackType"]].drop_duplicates(subset=["senderId"])

        msg_df.to_csv(os.path.join(rep_dir, "messageLog.csv"), index=False)
        truth_df.to_csv(os.path.join(rep_dir, "groundTruth.csv"), index=False)

        n_benign = (chunk["attackType"] == 0).sum()
        n_attack = (chunk["attackType"] != 0).sum()
        print(f"  rep{rep}: {len(chunk)} msgs, {len(truth_df)} senders, "
              f"{n_benign} benign / {n_attack} attack")

    print(f"  VeReMi conversion complete!")
    return True


def setup_cic(zip_path, dest_dir):
    """Extract CIC-IDS2017 zip and flatten."""
    print(f"\n  Extracting CIC-IDS2017...")
    os.makedirs(dest_dir, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)

    # Flatten subdirectories
    for root, dirs, files in os.walk(dest_dir):
        for f in files:
            if f.endswith(".csv") and root != dest_dir:
                src = os.path.join(root, f)
                dst = os.path.join(dest_dir, f)
                if not os.path.exists(dst):
                    shutil.move(src, dst)

    # Clean up empty subdirs
    for d in os.listdir(dest_dir):
        dp = os.path.join(dest_dir, d)
        if os.path.isdir(dp):
            shutil.rmtree(dp, ignore_errors=True)

    csvs = [f for f in os.listdir(dest_dir) if f.endswith(".csv")]
    print(f"  Extracted {len(csvs)} CSV files")

    # Clean up zip
    if os.path.exists(zip_path):
        os.remove(zip_path)

    return len(csvs) > 0


def main():
    print("=" * 60)
    print("  DOWNLOADING REAL DATASETS")
    print("=" * 60)

    os.makedirs(DATA_DIR, exist_ok=True)
    veremi_dir = os.path.join(DATA_DIR, "veremi")
    cic_dir = os.path.join(DATA_DIR, "cic_ids2017")

    # --- VeReMi ---
    print("\n" + "=" * 60)
    print("  [1/2] VeReMi Dataset (Zenodo, ~760 MB)")
    print("=" * 60)

    veremi_csv = os.path.join(DATA_DIR, "balanced_veremi_dataset.csv")

    # Check if already converted
    if os.path.exists(os.path.join(veremi_dir, "rep1", "messageLog.csv")):
        print("  VeReMi data already present, skipping download.")
    else:
        if not os.path.exists(veremi_csv):
            ok = download(VEREMI_URL, veremi_csv, "VeReMi (Zenodo)", timeout=900)
            if not ok:
                print("  FAILED: Could not download VeReMi dataset.")
                print("  Please manually download from:")
                print(f"  {VEREMI_URL}")
                print(f"  Save as: {veremi_csv}")
            else:
                convert_veremi_csv(veremi_csv, veremi_dir)
                # Clean up raw CSV to save space
                # os.remove(veremi_csv)
        else:
            print(f"  Found existing {veremi_csv}, converting...")
            convert_veremi_csv(veremi_csv, veremi_dir)

    # --- CIC-IDS2017 ---
    print("\n" + "=" * 60)
    print("  [2/2] CIC-IDS2017 Dataset (UNB, ~500 MB)")
    print("=" * 60)

    cic_csvs = [f for f in os.listdir(cic_dir) if f.endswith(".csv")] \
        if os.path.exists(cic_dir) else []

    if len(cic_csvs) >= 7:
        print(f"  CIC-IDS2017 already present ({len(cic_csvs)} CSVs), skipping.")
    else:
        cic_zip = os.path.join(DATA_DIR, "MachineLearningCSV.zip")
        ok = download(CIC_URL, cic_zip, "CIC-IDS2017 (UNB)", timeout=900)
        if ok:
            setup_cic(cic_zip, cic_dir)
        else:
            print("  FAILED: UNB server may be down.")
            print("  Please manually download from:")
            print(f"  {CIC_URL}")
            print(f"  Extract CSVs to: {cic_dir}")

    print("\n" + "=" * 60)
    print("  DOWNLOAD COMPLETE")
    print("=" * 60)
    print("  Now run: python main.py --track all --save-models")


if __name__ == "__main__":
    main()
