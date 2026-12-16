<div align="center">

# KZ Steam Pricing AI

**Behavioral segmentation of Kazakhstan Steam players and interval regional KZT pricing recommendations for indie and AA publishers.**

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-KMeans_%2F_LogReg_%2F_MLP-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Monotone_GBDT-02569B?style=flat-square)
![SQLite](https://img.shields.io/badge/SQLite-API_Cache-003B57?style=flat-square&logo=sqlite&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-Automated_Tests-0A9EDC?style=flat-square&logo=pytest&logoColor=white)

[![Live Demo](https://img.shields.io/badge/Live_Demo-kz--steam--pricing--ai.streamlit.app-059669?style=for-the-badge)](https://kz-steam-pricing-ai.streamlit.app/)
[![Watch Video Demo](https://img.shields.io/badge/Watch_Video_Demo-YouTube-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://youtu.be/VI6ujSy3aso)

![KZ Steam Pricing AI — Regional Pricing Curves & Segment Analysis](results/experiment/figure1_kz_pricing.png)

[Overview](#overview) · [Key Features](#key-features) · [Architecture](#architecture) · [Empirical Results](#empirical-results) · [Tech Stack](#tech-stack) · [Repository Structure](#repository-structure) · [Local Setup](#local-setup)

**Applied Data Science · Leakage-Free Split Design · Monotone Pricing Models · Interactive Streamlit App**

</div>

> [!IMPORTANT]
> **Methodological Boundary.** This research pipeline models the probability of *engaged ownership* of paid Steam games from public player libraries rather than causal price elasticity or actual unit sales. Relative regional price recommendations are expressed as $\alpha = P_{\text{KZT}} / P_{\text{USD\_conv}}$ using a fixed National Bank of Kazakhstan exchange rate (`data/reference/fx_rates.csv`). Raw player exports (`data/raw/` with `SteamID64`, friend lists, SQLite cache) and `.env` are excluded via `.gitignore` for privacy.

## Overview

Setting regional prices in Kazakhstani Tenge (KZT) on Steam is difficult for indie and AA studios: naive USD conversion overprices games for local purchasing power, while generic store matrices ignore differences between budget indie buyers, mid-core collectors, and high-ticket AAA players.

**KZ Steam Pricing AI** implements an end-to-end **Python** research pipeline and interactive **Streamlit** dashboard (`app.py`) for segmenting Kazakhstan's Steam audience (`877` eligible players across `6` behavioral clusters) and generating interval regional price recommendations ($\alpha \in [0.25, 1.25]$) backed by leakage-free evaluation across **Logistic Regression**, **Monotone LightGBM**, and **MLP Neural Network** (`MLPClassifier`) models.

## Key Features

| Area | Highlights |
|:--|:--|
| **Leakage-Free 3×2 Split Design** | Paid games (`2023–2025` release window) are stratified into `calibration` (`50%`), `target_train` (`25%`), and `target_test` (`25%`), while players are split `train` (`67%`) / `test` (`33%`). Behavioral features and `K-Means` clusters are computed strictly on `calibration` (+ F2P) to avoid target leakage and collider bias. |
| **Behavioral Audience Segmentation** | Unsupervised `K-Means` clustering over calibration-window spending, indie share, library size, and median relative price ($\alpha$), isolating `6` Kazakhstan player segments while excluding geographic proxies (`loccityid`, `kz_friend_share`) from model features. |
| **Multi-Family Modeling & Monotonicity** | Compares `Global`, `Global+Activity`, `Cluster Intercept`, `Cluster×Alpha` (with nested LRT test), `LightGBM` with monotone price constraints (`monotone_constraints = -1` on `alpha` and `price_kzt`), and a `64×32` `MLPClassifier` bundled in `mlp_model_bundle.joblib`. |
| **Interval $\alpha$-Grid Pricing Engine** | Evaluates candidate relative prices on $\alpha \in [0.25, 1.25]$ (step `0.05`) to compute a compromise interval bounded by reach threshold $\alpha_{\text{reach}}$ within $\varepsilon = 0.05$ proxy-revenue tolerance (`monotone_curve_share = 1.0`). |
| **Interactive Streamlit Pricing Simulator** | Standalone dark-theme Streamlit UI (`app.py`, deployed on Streamlit Cloud) featuring genre presets, real-time MLP price-curve inference, model benchmark charts, segment profiles, and Steamworks KZT tier comparisons. |
| **Cached Collection & Reproducible Exports** | Modular collectors for public Steam groups, Steam Web API, Steam Store (`cc=kz`, `cc=us`), and ITAD giveaway/bundle filtering backed by SQLite caching, plus automated chart and Word-table export (`results/experiment/`). |

## Architecture

### Data Collection, Leakage-Free Modeling & Inference Pipeline

```mermaid
flowchart LR
    subgraph Collect["Collection and Cache (src/kz_steam_pricing/collect/)"]
        API["Steam Web / Store / ITAD APIs"] --> CACHE[("SQLite Cache\ndata/raw/")]
    end

    subgraph Split["Leakage-Free Split (features/)"]
        CACHE --> CAL["Calibration Games (50%) -> K-Means (K=6)"]
        CACHE --> TR["Train Players x Target Train Games"]
        CACHE --> TE["Test Players x Target Test Games"]
    end

    subgraph Modeling["Models and Alpha Grid (models/, pricing/)"]
        CAL --> MOD["LogReg / Monotone LightGBM / MLP (64x32)"]
        TR --> MOD
        MOD --> EVAL["Held-Out Metrics & Bootstrap 95% CI"]
        TE --> EVAL
        MOD --> GRID["Alpha-Grid Pricing Curves & Intervals"]
    end

    subgraph App["Interactive Delivery"]
        GRID --> ART["results/experiment/ (JSON, CSV, joblib, PNG)"]
        ART --> UI["Streamlit Pricing App (app.py)"]
    end
```

## Empirical Results

Evaluated on the held-out real Kazakhstan experiment (`results/experiment/experiment_summary.json`: `877` eligible players, `588` train / `289` test, `199` held-out test games, `6` behavioral clusters):

| Model | Family | ROC-AUC | PR-AUC | Brier Score | Log Loss |
|:--|:--|--:|--:|--:|--:|
| **Global LogReg** | Linear | `0.6317` | `0.2768` | `0.1529` | `0.4787` |
| **Cluster×Alpha LogReg** | Linear | `0.6631` | `0.3169` | `0.1497` | `0.4693` |
| **Activity+Cluster×Alpha LogReg** | Linear | `0.6867` | `0.3479` | `0.1467` | `0.4604` |
| **Cluster LightGBM (Monotone)** | GBDT | `0.6508` | `0.3015` | `0.1512` | `0.4738` |
| **Activity+Cluster LightGBM (Monotone)** | GBDT | `0.6636` | `0.3233` | `0.1496` | `0.4701` |
| **Cluster MLPClassifier** | Neural Net | `0.6222` | `0.2770` | `0.1541` | `0.4850` |
| **Activity+Cluster MLPClassifier** | Neural Net | `0.6733` | `0.3366` | `0.1483` | `0.4661` |

## Tech Stack

- **Language:** Python `3.11+`
- **Data & Statistics:** `numpy`, `pandas`, `scipy`, `statsmodels`, `pyarrow`
- **Machine Learning:** `scikit-learn` (`KMeans`, `LogisticRegression`, `MLPClassifier`), `lightgbm`, `joblib`
- **Web UI & Visualization:** `streamlit` (`1.35+`), `matplotlib`
- **Configuration & Testing:** `pyyaml`, `python-dotenv`, `sqlite3`, `pytest`

## Repository Structure

```text
Steam_pricing/
├── README.md
├── app.py                              # Standalone Streamlit UI & live MLP pricing simulator
├── run_ui.bat                          # Portable Windows launcher for Streamlit
├── pyproject.toml                      # Package metadata & Python dependencies
├── requirements.txt                    # Deployment dependencies for Streamlit Cloud
├── .env.example                        # Template for optional STEAM_API_KEY & ITAD_API_KEY
├── config/
│   └── experiment.yaml                 # Splits, alpha grid, model & robustness config
├── data/
│   └── reference/                      # External FX rates (NBK USD/KZT) & Steamworks tiers
├── docs/                               # Methodology spec (SPEC.md) & project status
├── results/
│   ├── experiment/                     # Real experiment metrics, CSVs, MLP bundle & figure
│   └── synthetic_demo/                 # End-to-end synthetic verification artifacts
├── src/kz_steam_pricing/
│   ├── cli.py                          # CLI entrypoints (collect-groups, run-sqlite, etc.)
│   ├── collect/                        # Steam group seeds, Web/Store API & ITAD collectors
│   ├── features/                       # Leakage-free 3x2 split & behavioral feature builder
│   ├── models/                         # K-Means segmentation & LogReg/LightGBM/MLP trainers
│   ├── pricing/                        # Alpha-grid optimizer & MLP inference helper
│   ├── eval/                           # Bootstrap metrics & ablation checks
│   ├── pipeline/                       # Experiment orchestrator
│   └── publish/                        # Chart & table artifact exporters
└── tests/                              # Pytest unit tests for splits, metrics, MLP & alpha grid
```

## Local Setup

### Prerequisites

- Python `3.11+`

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch the Streamlit Application

```bash
streamlit run app.py
```

The interactive app loads the pre-computed experiment artifacts (`results/experiment/`) and `mlp_model_bundle.joblib` without requiring live Steam or ITAD API keys.

### 3. Run Automated Tests

```bash
pytest -v
```

### 4. Optional Live Data Collection

To run fresh Steam/ITAD collection locally, copy `.env.example` to `.env` (gitignored) and provide `STEAM_API_KEY` and `ITAD_API_KEY`.

---

<div align="center">

**KZ Steam Pricing AI** · Behavioral Segmentation & Regional KZT Pricing Research

[Live Demo](https://kz-steam-pricing-ai.streamlit.app/) · [Watch Video Demo](https://youtu.be/VI6ujSy3aso)

*All rights reserved. This repository is published strictly as a technical portfolio showcase.*

</div>
