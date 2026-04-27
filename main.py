#!/usr/bin/env python3
"""
VANET ML Security — Main Pipeline

End-to-end CLI for training and evaluating Sybil, Blackhole,
and Grayhole attack detectors for Vehicular Ad-hoc Networks.

Usage:
    python main.py --track all --data-dir data --output-dir results
    python main.py --track a --data-dir data --output-dir results
    python main.py --help
"""

import argparse
import os
import sys
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.features_sybil import SybilDetector
from src.features_routing import BlackholeDetector
from src.features_grayhole import GrayholeDetector
from src.unified import UnifiedVANETDetector
from src.evaluation import evaluate_model, generate_report, mcnemar_test
from src.visualizations import (
    generate_track_figures,
    plot_roc_comparison,
    plot_metric_comparison,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="VANET ML Security — Multi-Attack Detection System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --track all
  python main.py --track a --data-dir data --output-dir results
  python main.py --track b --n-estimators 100
  python main.py --track c --test-size 0.2
        """,
    )

    parser.add_argument(
        "--track", type=str, default="all",
        choices=["a", "b", "c", "all"],
        help="Which attack track to run: a=Sybil, b=Blackhole, c=Grayhole, all=All"
    )
    parser.add_argument(
        "--data-dir", type=str, default="data",
        help="Root data directory (default: data/)"
    )
    parser.add_argument(
        "--output-dir", type=str, default="results",
        help="Output directory for results (default: results/)"
    )
    parser.add_argument(
        "--n-estimators", type=int, default=50,
        help="Number of trees for Random Forest (default: 50)"
    )
    parser.add_argument(
        "--test-size", type=float, default=0.3,
        help="Test split ratio for tracks B/C (default: 0.3)"
    )
    parser.add_argument(
        "--random-state", type=int, default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--save-models", action="store_true",
        help="Save trained models to output directory"
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Run with synthetic demo data (no real datasets needed)"
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Demo Mode — Run with synthetic data for testing
# ---------------------------------------------------------------------------

def generate_demo_data():
    """Generate synthetic data to demonstrate the pipeline without real datasets."""
    import numpy as np
    import pandas as pd

    np.random.seed(42)
    n = 1000

    print("\n[Demo] Generating synthetic data...")

    # --- Sybil demo data ---
    sybil_data = pd.DataFrame({
        "senderId": np.random.randint(1, 50, n),
        "rssi": np.random.normal(-60, 15, n),
        "distance": np.random.uniform(0, 400, n),
        "pos_x": np.random.uniform(0, 1000, n),
        "pos_y": np.random.uniform(0, 1000, n),
        "speed": np.random.uniform(0, 50, n),
        "rcvTime": np.cumsum(np.random.exponential(0.5, n)),
        "attackType": np.random.choice([0, 0, 0, 1, 2, 4], n),
    })
    sybil_data["sender_recv_dist"] = sybil_data["distance"]

    # --- CIC-IDS2017 demo data ---
    cic_data = pd.DataFrame({
        "Flow Duration": np.random.exponential(100000, n),
        "Total Fwd Packets": np.random.randint(1, 100, n),
        "Total Backward Packets": np.random.randint(0, 80, n),
        "Total Length of Fwd Packets": np.random.exponential(5000, n),
        "Total Length of Bwd Packets": np.random.exponential(3000, n),
        "Flow Bytes/s": np.random.exponential(10000, n),
        "Flow Packets/s": np.random.exponential(100, n),
        "Fwd Packets/s": np.random.exponential(50, n),
        "Bwd Packets/s": np.random.exponential(50, n),
        "Packet Length Mean": np.random.exponential(500, n),
        "Packet Length Std": np.random.exponential(200, n),
        "Packet Length Variance": np.random.exponential(50000, n),
        "Flow IAT Mean": np.random.exponential(50000, n),
        "Flow IAT Std": np.random.exponential(30000, n),
        "Fwd IAT Mean": np.random.exponential(40000, n),
        "Bwd IAT Mean": np.random.exponential(40000, n),
        "Average Packet Size": np.random.exponential(400, n),
        "Fwd Header Length": np.random.randint(20, 60, n),
        "Source IP": [f"192.168.1.{i % 100}" for i in range(n)],
        "Label": np.random.choice(
            ["BENIGN", "BENIGN", "BENIGN", "DoS Hulk", "DDoS",
             "PortScan", "Infiltration"], n
        ),
    })

    return sybil_data, cic_data


def run_demo(args):
    """Run the full pipeline with synthetic demo data."""
    from src.features_sybil import (
        build_fusion_features,
        FEATURE_COLUMNS, train_sybil_model,
    )
    from src.features_routing import (
        extract_blackhole_features, label_blackhole,
        train_blackhole_model,
    )
    from src.features_grayhole import (
        GrayholeFeatureExtractor, build_grayhole_dataset,
        train_grayhole_model,
    )
    from sklearn.model_selection import train_test_split

    sybil_data, cic_data = generate_demo_data()
    fig_dir = os.path.join(args.output_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    all_results = {}
    all_metrics = {}

    # --- Track A: Sybil ---
    if args.track in ("a", "all"):
        print("\n" + "=" * 50)
        print("TRACK A — SYBIL DETECTION (Demo)")
        print("=" * 50)

        sybil_featured = build_fusion_features(sybil_data)

        X = sybil_featured[FEATURE_COLUMNS].fillna(0)
        y = (sybil_featured["attackType"] != 0).astype(int)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=args.test_size, random_state=args.random_state,
            stratify=y,
        )

        model = train_sybil_model(X_train, y_train, args.n_estimators)
        preds = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]

        results = {
            "y_true": y_test.values, "y_pred": preds,
            "y_proba": proba, "feature_names": FEATURE_COLUMNS,
            "model": model,
        }
        metrics = evaluate_model(y_test, preds, proba)
        all_results["sybil"] = results
        all_metrics["sybil"] = metrics

        generate_track_figures("sybil", results, metrics, fig_dir)
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  F1:       {metrics['f1']:.4f}")

    # --- Track B: Blackhole ---
    if args.track in ("b", "all"):
        print("\n" + "=" * 50)
        print("TRACK B — BLACKHOLE DETECTION (Demo)")
        print("=" * 50)

        X_bh, feature_names = extract_blackhole_features(cic_data)
        y_bh = label_blackhole(cic_data)

        X_train, X_test, y_train, y_test = train_test_split(
            X_bh, y_bh, test_size=args.test_size,
            random_state=args.random_state, stratify=y_bh,
        )

        model = train_blackhole_model(X_train, y_train, args.n_estimators)
        preds = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]

        results = {
            "y_true": y_test.values, "y_pred": preds,
            "y_proba": proba, "feature_names": feature_names,
            "model": model,
        }
        metrics = evaluate_model(y_test, preds, proba)
        all_results["blackhole"] = results
        all_metrics["blackhole"] = metrics

        generate_track_figures("blackhole", results, metrics, fig_dir)
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  F1:       {metrics['f1']:.4f}")

    # --- Track C: Grayhole ---
    if args.track in ("c", "all"):
        print("\n" + "=" * 50)
        print("TRACK C — GRAYHOLE DETECTION (Demo)")
        print("=" * 50)

        extractor = GrayholeFeatureExtractor(window=50)
        X_gh, y_gh = build_grayhole_dataset(cic_data, extractor)

        if len(X_gh) > 0:
            unique_labels = y_gh.unique()
            stratify = y_gh if len(unique_labels) > 1 else None

            X_train, X_test, y_train, y_test = train_test_split(
                X_gh, y_gh, test_size=args.test_size,
                random_state=args.random_state, stratify=stratify,
            )

            model = train_grayhole_model(X_train, y_train, args.n_estimators)
            preds = model.predict(X_test)
            proba = model.predict_proba(X_test)[:, 1]

            results = {
                "y_true": y_test.values, "y_pred": preds,
                "y_proba": proba,
                "feature_names": list(X_gh.columns),
                "model": model,
            }
            metrics = evaluate_model(y_test, preds, proba)
            all_results["grayhole"] = results
            all_metrics["grayhole"] = metrics

            generate_track_figures("grayhole", results, metrics, fig_dir)
            print(f"  Accuracy: {metrics['accuracy']:.4f}")
            print(f"  F1:       {metrics['f1']:.4f}")
        else:
            print("  [WARN] Not enough grayhole features extracted")

    # --- Combined Report ---
    if all_results:
        print("\n" + "=" * 50)
        print("GENERATING COMBINED REPORT")
        print("=" * 50)
        generate_report(all_results, fig_dir)

        if len(all_results) > 1:
            plot_roc_comparison(
                all_results, save_path=os.path.join(fig_dir, "roc_comparison.png")
            )
            plot_metric_comparison(
                all_metrics, save_path=os.path.join(fig_dir, "metric_comparison.png")
            )

    print("\n[OK] Demo pipeline complete! Results saved to:", args.output_dir)


# ---------------------------------------------------------------------------
# Real Data Pipeline
# ---------------------------------------------------------------------------

def run_track_a(args):
    """Run Track A — Sybil detection with real VeReMi data."""
    veremi_path = os.path.join(args.data_dir, "veremi")
    fig_dir = os.path.join(args.output_dir, "figures")

    detector = SybilDetector(
        n_estimators=args.n_estimators,
        random_state=args.random_state,
    )
    detector.load_data(veremi_path)
    detector.train()
    results = detector.evaluate()

    metrics = evaluate_model(results["y_true"], results["y_pred"],
                             results["y_proba"])
    generate_track_figures("sybil", results, metrics, fig_dir)

    if args.save_models:
        detector.save_model(os.path.join(args.output_dir, "models", "sybil_model.pkl"))

    return results, metrics


def run_track_b(args):
    """Run Track B — Blackhole detection with real CIC-IDS2017 data."""
    cic_path = os.path.join(args.data_dir, "cic_ids2017")
    fig_dir = os.path.join(args.output_dir, "figures")

    detector = BlackholeDetector(
        n_estimators=args.n_estimators,
        random_state=args.random_state,
        test_size=args.test_size,
    )
    detector.load_data(cic_path)
    detector.train()
    results = detector.evaluate()

    metrics = evaluate_model(results["y_true"], results["y_pred"],
                             results["y_proba"])
    generate_track_figures("blackhole", results, metrics, fig_dir)

    if args.save_models:
        detector.save_model(
            os.path.join(args.output_dir, "models", "blackhole_model.pkl")
        )

    return results, metrics


def run_track_c(args):
    """Run Track C — Grayhole detection with real CIC-IDS2017 data."""
    cic_path = os.path.join(args.data_dir, "cic_ids2017")
    fig_dir = os.path.join(args.output_dir, "figures")

    detector = GrayholeDetector(
        n_estimators=args.n_estimators,
        random_state=args.random_state,
        test_size=args.test_size,
    )
    detector.load_data(cic_path)
    detector.train()
    results = detector.evaluate()

    metrics = evaluate_model(results["y_true"], results["y_pred"],
                             results["y_proba"])
    generate_track_figures("grayhole", results, metrics, fig_dir)

    if args.save_models:
        detector.save_model(
            os.path.join(args.output_dir, "models", "grayhole_model.pkl")
        )

    return results, metrics


def main():
    args = parse_args()

    print("=" * 60)
    print("  VANET ML Security — Multi-Attack Detection System")
    print("=" * 60)
    print(f"  Track:        {args.track}")
    print(f"  Data dir:     {args.data_dir}")
    print(f"  Output dir:   {args.output_dir}")
    print(f"  Estimators:   {args.n_estimators}")
    print(f"  Demo mode:    {args.demo}")
    print("=" * 60)

    start_time = time.time()

    if args.demo:
        run_demo(args)
    else:
        all_results = {}
        all_metrics = {}
        fig_dir = os.path.join(args.output_dir, "figures")

        try:
            if args.track in ("a", "all"):
                print("\n--- Track A: Sybil Detection ---")
                res, met = run_track_a(args)
                all_results["sybil"] = res
                all_metrics["sybil"] = met

            if args.track in ("b", "all"):
                print("\n--- Track B: Blackhole Detection ---")
                res, met = run_track_b(args)
                all_results["blackhole"] = res
                all_metrics["blackhole"] = met

            if args.track in ("c", "all"):
                print("\n--- Track C: Grayhole Detection ---")
                res, met = run_track_c(args)
                all_results["grayhole"] = res
                all_metrics["grayhole"] = met

        except FileNotFoundError as e:
            print(f"\n[ERROR] {e}")
            print("\nTo run with real data, place dataset files in:")
            print(f"  Sybil:     {os.path.join(args.data_dir, 'veremi', 'rep<N>')}")
            print(f"  Blackhole: {os.path.join(args.data_dir, 'cic_ids2017', '*.csv')}")
            print(f"\nOr run with --demo to use synthetic data:")
            print(f"  python main.py --track all --demo")
            sys.exit(1)

        # Combined report
        if all_results:
            generate_report(all_results, fig_dir)
            if len(all_results) > 1:
                plot_roc_comparison(
                    all_results,
                    save_path=os.path.join(fig_dir, "roc_comparison.png"),
                )
                plot_metric_comparison(
                    all_metrics,
                    save_path=os.path.join(fig_dir, "metric_comparison.png"),
                )

    elapsed = time.time() - start_time
    print(f"\n[OK] Pipeline complete in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
