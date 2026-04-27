# VANET ML Security — Multi-Attack Detection System

A machine-learning backend for securing Vehicular Ad-hoc Networks (VANETs) against **Sybil**, **Blackhole**, and **Grayhole** attacks using Random Forest classifiers.

## Project Structure

```
vanet-ml-security/
├── data/
│   ├── veremi/              ← Raw VeReMi dataset files
│   └── cic_ids2017/         ← Raw CIC-IDS2017 dataset files
├── notebooks/
│   ├── track_a_sybil.py
│   ├── track_b_blackhole.py
│   ├── track_c_grayhole.py
│   └── unified_detection.py
├── src/
│   ├── features_sybil.py    ← Track A: Sybil detection
│   ├── features_routing.py  ← Track B: Blackhole detection
│   ├── features_grayhole.py ← Track C: Grayhole detection
│   ├── unified.py           ← Unified multi-track detector
│   ├── evaluation.py        ← Metrics, plots, McNemar test
│   └── visualizations.py    ← Charts and figures
├── tests/                   ← Unit tests
├── results/figures/          ← Generated plots and metrics
├── main.py                  ← CLI entry point
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Datasets

| Dataset | Attack Track | Source |
|---|---|---|
| VeReMi | Sybil (Track A) | github.com/VeReMi-dataset/VeReMi |
| VeReMi Extension | Sybil (additional) | github.com/josephkamel/VeReMi-Dataset |
| CIC-IDS2017 | Blackhole / Grayhole (Tracks B, C) | unb.ca/cic/datasets/ids-2017.html |

Place dataset files in the corresponding `data/` subdirectories.

## Usage

```bash
# Run all tracks
python main.py --track all --data-dir data --output-dir results

# Run individual tracks
python main.py --track a --data-dir data --output-dir results
python main.py --track b --data-dir data --output-dir results
python main.py --track c --data-dir data --output-dir results

# Run tests
python -m pytest tests/ -v
```

## Attack Detection Tracks

- **Track A (Sybil):** Detects forged vehicle identities using RSSI confidence intervals and position/speed variance features from the VeReMi dataset.
- **Track B (Blackhole):** Detects nodes that drop all traffic using flow-level features from CIC-IDS2017.
- **Track C (Grayhole):** Detects nodes that selectively drop traffic using sliding-window Packet Delivery Ratio (PDR) analysis.
- **Unified Layer:** Combines all three detectors for comprehensive node-level threat assessment.
