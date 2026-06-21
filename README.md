# Yatayat Niyantran

A full-stack ML system for event traffic command centers: a stacked ensemble
(CatBoost + LightGBM + XGBoost) for congestion severity, a leakage-free time-series
duration model with quantile uncertainty bounds, a road-closure risk classifier, and
graph-based diversion routing on a live OSMnx road network — trained end-to-end on
8,000+ real Bengaluru ASTRAM event records.

**Live demo:** deployed on Hugging Face Spaces (Docker)
**Repo:** https://huggingface.co/spaces/DARKSKD/Yatayat-Niyantran

## Problem Statement

**Event-Driven Congestion (Planned & Unplanned)**

Political rallies, festivals, sports events, construction activities, and sudden
gatherings create localized traffic breakdowns. Today:

- Event impact is not quantified in advance.
- Resource deployment is experience-driven, not data-driven.
- There is no post-event learning system.

**Direction:** How can historical and real-time data be used to forecast
event-related traffic impact and recommend optimal manpower, barricading, and
diversion plans?

## Our Approach

| Challenge | What we built |
|---|---|
| Impact not quantified in advance | Congestion severity index + a stacked ML ensemble (CatBoost + LightGBM + XGBoost), plus a duration model predicting how long an incident will last |
| Resource deployment is experience-driven | A manpower/barricade recommendation engine and a deployment map showing where to place officers, not just how many |
| No post-event learning system | A feedback tab that logs actual outcomes after an event resolves, for future retraining |
| No early warning on road closures | A road-closure risk classifier (CatBoost, AUC-evaluated) flagging high-closure-risk events at creation time |
| No routing guidance during an event | Traffic-aware diversion routing comparing the shortest path against an AI-optimum, congestion-weighted path |

## Features

- **Congestion prediction** - stacked ensemble (CatBoost + LightGBM + XGBoost meta-model)
- **Duration forecasting** - rolling spatio-temporal features, log-target, time-based
  train/test split (train on past, test on future), with P50/P90 quantile ranges
  instead of a single point estimate
- **Road-closure risk classifier** - CatBoost, AUC + F1-tuned threshold, time-based
  split, independent of the congestion formula
- **Manpower & barricade planning** - officer count recommendation plus a deployment
  map (inner zone, outer ring, barricade points)
- **City risk heatmap** - real incident density with clustered high-risk markers
- **Diversion routing** - traffic-weighted shortest path vs. plain shortest path on
  an OSMnx road graph (falls back to a synthetic corridor graph if OSMnx is
  unavailable)
- **Post-event learning** - log actual outcomes to feed future retraining

## Tech Stack

Python, Gradio, CatBoost, LightGBM, XGBoost, scikit-learn, NetworkX, OSMnx, Folium,
Plotly, pandas/numpy.

## There are 2 ways to Run : 

## 1. Run Locally

```bash
git clone https://github.com/DARKSKD/Yatayat-Niyantran.git
cd Yatayat-Niyantran
pip install -r requirements.txt
python app.py
```

## 2. Run with Docker

```bash
docker build -t yatayat-niyantran .
docker run -p 7860:7860 yatayat-niyantran
```

## Project Structure

```
app.py                          # Gradio app: training pipeline + UI
requirements.txt
Dockerfile
dataset.csv                     # real event data (not committed if private)
Yatayat_Niyantran_Analysis.ipynb  # full modeling notebook
```
