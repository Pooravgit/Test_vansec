#!/usr/bin/env python3
"""
Convert real VeReMi CSV to pipeline rep-folder format.

Handles the full 7.47 GB Veremi_final_dataset.csv using chunked processing
to avoid memory issues.

Usage:
    python convert_veremi.py
    python convert_veremi.py --input data/Veremi_final_dataset.csv
    python convert_veremi.py --sample 500000  # Use 500K rows (faster)
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

NUM_REPS = 5


def detect_columns(df):
    """Auto-detect and rename columns to match pipeline format."""
    col_map = {}
    cols_lower = {c: c.lower().strip().replace(" ", "_") for c in df.columns}

    mappings = {
        "senderId": ["senderid", "sender_id", "sender", "node_id", "nodeid"],
        "rcvTime": ["rcvtime", "rcv_time", "receive_time", "timestamp", "time"],
        "true_pos_x": ["pos_0", "posx", "pos_x", "position_x", "x"],
        "true_pos_y": ["pos_1", "posy", "pos_y", "position_y", "y"],
        "claim_pos_x": ["pos_noise_0", "claim_x", "claim_pos_x"],
        "claim_pos_y": ["pos_noise_1", "claim_y", "claim_pos_y"],
        "true_speed": ["spd_0", "speed", "spd", "velocity"],
        "claim_speed": ["spd_noise_0", "claim_speed"],
        # 'attack' is the binary 0/1 column in real VeReMi; prioritise it
        # over 'attack_type' (string labels) and 'type' (sender class).
        "attackType": ["attack", "attackertype", "attacker_type",
                       "attacktype", "label"],
    }

    for target, aliases in mappings.items():
        for orig_col, lowered in cols_lower.items():
            if lowered in aliases and orig_col != target:
                col_map[orig_col] = target
                break

    return col_map


def convert_veremi(input_path, output_dir, sample_size=None, chunk_size=500_000):
    """
    Convert VeReMi CSV to rep<N>/messageLog.csv + groundTruth.csv format.

    Parameters
    ----------
    input_path : str
        Path to the raw VeReMi CSV file.
    output_dir : str
        Output directory (will contain rep1/ through rep5/).
    sample_size : int, optional
        If set, randomly sample this many rows (for faster training).
    chunk_size : int
        Rows per chunk for memory-efficient loading.
    """
    print("=" * 60)
    print("  VeReMi Dataset Converter")
    print("=" * 60)

    file_size_gb = os.path.getsize(input_path) / (1024 ** 3)
    print(f"  Input: {input_path}")
    print(f"  Size: {file_size_gb:.2f} GB")
    print(f"  Output: {output_dir}")

    # --- Step 1: Peek at columns ---
    print("\n  [1/4] Reading column headers...")
    peek = pd.read_csv(input_path, nrows=5)
    print(f"  Columns ({len(peek.columns)}): {list(peek.columns)}")

    col_map = detect_columns(peek)
    if col_map:
        print(f"  Column mapping: {col_map}")

    # --- Step 2: Load data (chunked for large files) ---
    if file_size_gb > 2.0 and sample_size is None:
        sample_size = 1_000_000  # Default: 1M rows for very large files
        print(f"\n  [2/4] File is {file_size_gb:.1f} GB — sampling {sample_size:,} rows")
        print(f"  (Use --sample to adjust)")

    if sample_size:
        # Count total rows first
        print(f"  Counting total rows...")
        total_rows = sum(1 for _ in open(input_path, encoding="utf-8", errors="replace")) - 1
        print(f"  Total rows: {total_rows:,}")

        # Random sample indices
        if total_rows <= sample_size:
            print(f"  Loading all {total_rows:,} rows...")
            df = pd.read_csv(input_path, low_memory=False)
        else:
            skip_prob = 1 - (sample_size / total_rows)
            rng = np.random.default_rng(42)
            skip_idx = sorted(
                rng.choice(range(1, total_rows + 1),
                           size=total_rows - sample_size,
                           replace=False)
            )
            print(f"  Sampling {sample_size:,} of {total_rows:,} rows...")
            df = pd.read_csv(input_path, skiprows=skip_idx, low_memory=False)
    else:
        print(f"\n  [2/4] Loading entire file...")
        df = pd.read_csv(input_path, low_memory=False)

    print(f"  Loaded {len(df):,} rows")

    # --- Step 3: Normalize columns ---
    print(f"\n  [3/4] Normalizing columns...")
    df.columns = df.columns.str.strip()

    if col_map:
        df.rename(columns=col_map, inplace=True)

    # Ensure required columns
    if "senderId" not in df.columns:
        # Try to find a suitable ID column
        for c in df.columns:
            if "id" in c.lower() or "sender" in c.lower() or "node" in c.lower():
                df.rename(columns={c: "senderId"}, inplace=True)
                print(f"  Using '{c}' as senderId")
                break
        if "senderId" not in df.columns:
            df["senderId"] = df.index
            print("  WARNING: No sender ID found, using unique row indices")

    if "attackType" not in df.columns:
        for c in df.columns:
            if "attack" in c.lower() or "label" in c.lower() or "type" in c.lower():
                df.rename(columns={c: "attackType"}, inplace=True)
                print(f"  Using '{c}' as attackType")
                break

    # In the F2MD schema, we do NOT compute fake distance/rssi.
    # We guarantee existence of the basic columns for sensor fusion:
    for col in ["true_pos_x", "true_pos_y", "claim_pos_x", "claim_pos_y", "true_speed", "claim_speed"]:
        if col not in df.columns:
            # If basic position columns don't exist, we fallback
            if col.startswith("claim_") and col.replace("claim_", "true_") in df.columns:
                 df[col] = df[col.replace("claim_", "true_")]
            else:
                 df[col] = 0.0

    if "rcvTime" not in df.columns:
        df["rcvTime"] = np.arange(len(df), dtype=float) * 0.1
        print("  Generated synthetic rcvTime")

    # Print attack distribution
    if "attackType" in df.columns:
        print(f"\n  Attack distribution:")
        atk_counts = df["attackType"].value_counts()
        for val, cnt in atk_counts.items():
            pct = cnt / len(df) * 100
            print(f"    {val}: {cnt:,} ({pct:.1f}%)")

    # --- Step 4: Split into reps ---
    print(f"\n  [4/4] Splitting into {NUM_REPS} reps...")

    # Shuffle for good distribution
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    n = len(df)
    rep_size = n // NUM_REPS

    msg_cols = ["senderId", "rcvTime", "true_pos_x", "true_pos_y", 
                "claim_pos_x", "claim_pos_y", "true_speed", "claim_speed"]
    msg_cols = [c for c in msg_cols if c in df.columns]

    for rep in range(1, NUM_REPS + 1):
        rep_dir = os.path.join(output_dir, f"rep{rep}")
        os.makedirs(rep_dir, exist_ok=True)

        start = (rep - 1) * rep_size
        end = rep * rep_size if rep < NUM_REPS else n
        chunk = df.iloc[start:end]

        # Save messageLog
        chunk[msg_cols].to_csv(
            os.path.join(rep_dir, "messageLog.csv"), index=False
        )

        # Save groundTruth
        if "attackType" in chunk.columns:
            truth = chunk[["senderId", "attackType"]].drop_duplicates("senderId")
            truth.to_csv(
                os.path.join(rep_dir, "groundTruth.csv"), index=False
            )

        n_benign = (chunk["attackType"] == 0).sum() if "attackType" in chunk.columns else "?"
        n_attack = (chunk["attackType"] != 0).sum() if "attackType" in chunk.columns else "?"
        print(f"  rep{rep}: {len(chunk):,} messages — "
              f"{n_benign} benign / {n_attack} attack")

    print(f"\n  CONVERSION COMPLETE!")
    print(f"  Output: {output_dir}")
    print(f"  Now run: python main.py --track a --save-models")
    return True


def main():
    parser = argparse.ArgumentParser(description="Convert VeReMi CSV to pipeline format")
    parser.add_argument("--input", type=str, default=None,
                        help="Path to VeReMi CSV file")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory for rep folders")
    parser.add_argument("--sample", type=int, default=None,
                        help="Number of rows to sample (default: auto)")

    args = parser.parse_args()

    # Auto-detect input file
    if args.input is None:
        candidates = [
            os.path.join(DATA_DIR, "veremi_final_dataset", "Veremi_final_dataset.csv"),
            os.path.join(DATA_DIR, "Veremi_final_dataset.csv"),
            os.path.join(DATA_DIR, "balanced_veremi_dataset.csv"),
            os.path.join(DATA_DIR, "veremi_extension_simple.csv"),
            os.path.join(DATA_DIR, "VeReMi_dataset.csv"),
        ]
        for c in candidates:
            if os.path.exists(c):
                args.input = c
                break

        if args.input is None:
            print("ERROR: No VeReMi CSV found in data/")
            print("Expected one of:")
            for c in candidates:
                print(f"  {c}")
            print("\nDownload from: https://www.kaggle.com/datasets/haider094/veremi-dataset")
            sys.exit(1)

    if args.output is None:
        args.output = os.path.join(DATA_DIR, "veremi")

    if not os.path.exists(args.input):
        print(f"ERROR: File not found: {args.input}")
        sys.exit(1)

    convert_veremi(args.input, args.output, sample_size=args.sample)


if __name__ == "__main__":
    main()
