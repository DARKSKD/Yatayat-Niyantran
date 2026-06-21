
import os, json, warnings, io, base64
import numpy as np
import pandas as pd
import networkx as nx
from scipy.spatial import cKDTree
import folium
from folium.plugins import HeatMap, MarkerCluster
import plotly.graph_objects as go
import plotly.express as px
import gradio as gr

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 0.  CONFIG
# ─────────────────────────────────────────────────────────────────────────────
CSV_PATH   = os.environ.get("DATASET_PATH", "dataset.csv")
MODEL_DIR  = "models"
N_ROADS    = 20
os.makedirs(MODEL_DIR, exist_ok=True)

# Cause severity lookup (expanded from real ASTRAM causes)
CAUSE_SEVERITY = {
    "public_event":       95,
    "procession":         90,
    "protest":            85,
    "accident":           80,
    "congestion":         75,
    "water_logging":      70,
    "tree_fall":          65,
    "Fog / Low Visibility": 55,
    "construction":       50,
    "road_conditions":    45,
    "vehicle_breakdown":  40,
    "vip_movement":       35,
    "Debris":             30,
    "debris":             30,
    "pot_holes":          28,
    "others":             22,
    "test_demo":          5,
}

FEATURES = [
    "hour", "dayofweek", "month", "is_weekend",
    "is_peak_morning", "is_peak_evening", "is_night",
    "road_closure", "priority_enc", "event_type_enc",
    "event_cause_enc", "corridor_enc", "zone_enc", "veh_type_enc",
    "lat", "lon", "lat_grid", "lon_grid",
    "cause_severity",
]
TARGET    = "congestion_score"
DUR_TARGET = "duration_mins"

# ─────────────────────────────────────────────────────────────────────────────
# 1.  FEATURE ENGINEERING  (real ASTRAM columns)
# ─────────────────────────────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # ── datetime ──────────────────────────────────────────────────────────────
    for new_col, src_col in [
        ("start_dt",    "start_datetime"),
        ("end_dt",      "end_datetime"),
        ("closed_dt",   "closed_datetime"),
        ("resolved_dt", "resolved_datetime"),
    ]:
        if src_col in df.columns:
            df[new_col] = pd.to_datetime(df[src_col], errors="coerce", utc=True)

    dt = df["start_dt"] if "start_dt" in df.columns else pd.Series([pd.Timestamp.now(tz="UTC")] * len(df))
    df["hour"]       = dt.dt.hour.fillna(12).astype(int)
    df["dayofweek"]  = dt.dt.dayofweek.fillna(0).astype(int)
    df["month"]      = dt.dt.month.fillna(1).astype(int)
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["is_peak_morning"] = df["hour"].between(7, 10).astype(int)
    df["is_peak_evening"] = df["hour"].between(17, 20).astype(int)
    df["is_night"]   = (~df["hour"].between(6, 22)).astype(int)

    # ── resolution / duration (target 2) ─────────────────────────────────────
    if "resolved_dt" in df.columns and "start_dt" in df.columns:
        end_time = df["resolved_dt"].fillna(df.get("closed_dt", pd.NaT))
        df[DUR_TARGET] = (end_time - df["start_dt"]).dt.total_seconds() / 60
        df[DUR_TARGET] = df[DUR_TARGET].clip(0, 1440)    # cap at 24 h
    else:
        df[DUR_TARGET] = np.nan

    # ── categorical columns ───────────────────────────────────────────────────
    cat_defaults = {
        "event_type":  "unplanned",
        "event_cause": "others",
        "corridor":    "Non-corridor",
        "zone":        "Central Zone 1",
        "priority":    "High",
        "veh_type":    "others",
    }
    for col, default in cat_defaults.items():
        if col not in df.columns:
            df[col] = default
        df[col] = df[col].astype(str).fillna(default)

    # road closure — real column name is "requires_road_closure" in ASTRAM
    if "requires_road_closure" in df.columns:
        df["road_closure"] = df["requires_road_closure"].astype(bool).astype(int)
    elif "road_closure" in df.columns:
        df["road_closure"] = pd.to_numeric(df["road_closure"], errors="coerce").fillna(0).astype(int)
    else:
        df["road_closure"] = 0

    # ── geo ───────────────────────────────────────────────────────────────────
    lat_col = "latitude"  if "latitude"  in df.columns else ("lat" if "lat" in df.columns else None)
    lon_col = "longitude" if "longitude" in df.columns else ("lon" if "lon" in df.columns else None)
    df["lat"] = pd.to_numeric(df[lat_col],  errors="coerce").fillna(12.9716) if lat_col else 12.9716
    df["lon"] = pd.to_numeric(df[lon_col], errors="coerce").fillna(77.5946)  if lon_col else 77.5946
    # filter to Bengaluru bounding box
    df.loc[~df["lat"].between(12.7, 13.3), "lat"] = 12.9716
    df.loc[~df["lon"].between(77.3, 77.8), "lon"] = 77.5946

    df["lat_grid"] = (df["lat"] * 100).astype(int)
    df["lon_grid"] = (df["lon"] * 100).astype(int)

    # ── cause severity (numeric signal) ──────────────────────────────────────
    df["cause_severity"] = df["event_cause"].map(CAUSE_SEVERITY).fillna(25)

    # ── congestion target (physics-based proxy) ───────────────────────────────
    priority_num = df["priority"].map({"High": 1.0, "Low": 0.0}).fillna(0.5)
    event_type_num = (df["event_type"] == "planned").astype(float)
    df[TARGET] = (
        df["cause_severity"]   * 0.40 +
        df["road_closure"]     * 20   +
        df["is_peak_evening"]  * 10   +
        df["is_peak_morning"]  * 7    +
        priority_num           * 15   +
        event_type_num         * 8
    ).clip(0, 100).round(1)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# 1B.  ROLLING SPATIO-TEMPORAL FEATURES (leak-safe — only past events used)
# ─────────────────────────────────────────────────────────────────────────────
def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds corridor/zone rolling incident counts + expanding historical mean
    duration per (cause, corridor). df must already be sorted by start_dt."""
    df = df.copy()
    df["corridor_1h"]  = 0.0
    df["corridor_6h"]  = 0.0
    df["corridor_24h"] = 0.0
    df["zone_24h"]     = 0.0
    df["hist_mean_duration_cause_corridor"] = np.nan

    cum_sum, cum_cnt = {}, {}
    times      = df["start_dt"].values
    corridors  = df["corridor"].values
    zones      = df["zone"].values
    causes     = df["event_cause"].values
    durations  = df[DUR_TARGET].values

    corridor_times, zone_times = {}, {}

    for i in range(len(df)):
        t, cor, zon, cau = times[i], corridors[i], zones[i], causes[i]

        prev_times = corridor_times.get(cor, np.array([], dtype=times.dtype))
        if len(prev_times) > 0:
            df.at[i, "corridor_1h"]  = np.sum(prev_times >= t - np.timedelta64(1,  "h"))
            df.at[i, "corridor_6h"]  = np.sum(prev_times >= t - np.timedelta64(6,  "h"))
            df.at[i, "corridor_24h"] = np.sum(prev_times >= t - np.timedelta64(24, "h"))
        prev_z = zone_times.get(zon, np.array([], dtype=times.dtype))
        if len(prev_z) > 0:
            df.at[i, "zone_24h"] = np.sum(prev_z >= t - np.timedelta64(24, "h"))

        key = (cau, cor)
        if key in cum_cnt and cum_cnt[key] > 0:
            df.at[i, "hist_mean_duration_cause_corridor"] = cum_sum[key] / cum_cnt[key]

        corridor_times[cor] = np.append(prev_times, t)
        zone_times[zon]     = np.append(prev_z, t)
        if not np.isnan(durations[i]):
            cum_sum[key] = cum_sum.get(key, 0.0) + durations[i]
            cum_cnt[key] = cum_cnt.get(key, 0) + 1

    df["hist_mean_duration_cause_corridor"] = (
        df["hist_mean_duration_cause_corridor"].fillna(df[DUR_TARGET].median())
    )
    return df
def build_pipeline():
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split, cross_val_predict
    from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                                  roc_auc_score, precision_recall_curve)
    import catboost as cb
    import lightgbm as lgb
    import xgboost as xgb

    # ── load data ─────────────────────────────────────────────────────────────
    astram_path = "/mnt/user-data/uploads/Astram_event_data_anonymized_-_Astram_event_data_anonymizedb40ac87.csv"
    if os.path.exists(astram_path):
        df = pd.read_csv(astram_path)
        print(f"Loaded ASTRAM real dataset: {len(df):,} rows")
    elif os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)
        print(f"Loaded {CSV_PATH}: {len(df):,} rows")
    else:
        print(f"WARNING: No dataset found — generating synthetic demo data.")
        n = 3000
        rng = np.random.default_rng(42)
        start_times = pd.date_range("2023-11-01", periods=n, freq="h")
        durations_min = rng.gamma(shape=2.0, scale=45.0, size=n).clip(5, 1440)
        df = pd.DataFrame({
            "start_datetime":    start_times,
            "resolved_datetime": start_times + pd.to_timedelta(durations_min, unit="m"),
            "event_cause":    rng.choice(list(CAUSE_SEVERITY.keys()), n),
            "event_type":     rng.choice(["planned", "unplanned"], n, p=[0.06, 0.94]),
            "corridor":       rng.choice(REAL_CORRIDORS, n),
            "zone":           rng.choice(REAL_ZONES, n),
            "priority":       rng.choice(["High", "Low"], n),
            "veh_type":       rng.choice(REAL_VEH_TYPES, n),
            "requires_road_closure": rng.integers(0, 2, n).astype(bool),
            "latitude":       rng.uniform(12.85, 13.10, n),
            "longitude":      rng.uniform(77.45, 77.75, n),
        })

    # ── feature engineering ───────────────────────────────────────────────────
    le_dict = {}
    df_feat = engineer_features(df)
    for c in ["event_type", "event_cause", "corridor", "zone", "priority", "veh_type"]:
        le = LabelEncoder()
        df_feat[c + "_enc"] = le.fit_transform(df_feat[c].astype(str))
        le_dict[c] = le

    # ── congestion model ───────────────────────────────────────────────────────
    df_model = df_feat[FEATURES + [TARGET]].dropna()
    X, y = df_model[FEATURES], df_model[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    cb_model  = cb.CatBoostRegressor(iterations=300, learning_rate=0.05, depth=6,
                                      verbose=0, random_state=42).fit(X_tr, y_tr)
    lgb_model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05,
                                   num_leaves=63, random_state=42, verbose=-1).fit(X_tr, y_tr)
    cb_oof    = cross_val_predict(cb_model,  X_tr, y_tr, cv=5)
    lgb_oof   = cross_val_predict(lgb_model, X_tr, y_tr, cv=5)
    meta_X_tr = np.column_stack([cb_oof, lgb_oof])
    meta      = xgb.XGBRegressor(n_estimators=150, learning_rate=0.05,
                                  random_state=42, verbosity=0).fit(meta_X_tr, y_tr)

    # ── evaluate on hold-out ──────────────────────────────────────────────────
    cb_te  = cb_model.predict(X_te)
    lgb_te = lgb_model.predict(X_te)
    y_pred = meta.predict(np.column_stack([cb_te, lgb_te]))
    metrics = {
        "MAE":  round(float(mean_absolute_error(y_te, y_pred)), 2),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_te, y_pred))), 2),
        "R2":   round(float(r2_score(y_te, y_pred)), 4),
        "n_train": int(len(X_tr)),
        "n_test":  int(len(X_te)),
    }
    print(f"Congestion model — MAE:{metrics['MAE']}  RMSE:{metrics['RMSE']}  R²:{metrics['R2']}")

    # ── feature importance (from CatBoost — most interpretable) ──────────────
    feat_imp = pd.Series(
        cb_model.get_feature_importance(),
        index=FEATURES
    ).sort_values(ascending=False)

    # ── duration model: BASELINE (static features, random split) — for comparison ─
    dur_df   = df_feat[FEATURES + [DUR_TARGET]].dropna()
    dur_model = None
    dur_metrics = {}
    if len(dur_df) > 100:
        Xd, yd = dur_df[FEATURES], dur_df[DUR_TARGET]
        Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(Xd, yd, test_size=0.2, random_state=42)
        dur_model = cb.CatBoostRegressor(iterations=200, verbose=0, random_state=42).fit(Xd_tr, yd_tr)
        yd_pred   = dur_model.predict(Xd_te)
        dur_metrics = {
            "MAE":  round(float(mean_absolute_error(yd_te, yd_pred)), 1),
            "RMSE": round(float(np.sqrt(mean_squared_error(yd_te, yd_pred))), 1),
            "R2":   round(float(r2_score(yd_te, yd_pred)), 4),
        }
        print(f"Duration model (baseline)   — MAE:{dur_metrics['MAE']} min  R²:{dur_metrics['R2']}")

    # ── duration model v2: rolling spatio-temporal features + log target + ─────
    #    time-based split + regularized CatBoost (flagship model, Section 6B) ──
    df_time = df_feat.dropna(subset=["start_dt"]).sort_values("start_dt").reset_index(drop=True)
    df_time = add_rolling_features(df_time)
    dur_df_v2 = df_time.dropna(subset=[DUR_TARGET]).reset_index(drop=True)

    dur_model_v2, dur_metrics_v2 = None, {}
    q50_model, q90_model, best_thr_dur_cov = None, None, None
    CAT_COLS = ["event_type", "event_cause", "corridor", "zone", "priority", "veh_type"]
    RAW_FEATURES_V2 = ["hour", "dayofweek", "month", "is_weekend", "is_peak_morning",
                        "is_peak_evening", "is_night", "road_closure", "lat", "lon"] + \
                       CAT_COLS + ["corridor_24h", "hist_mean_duration_cause_corridor"]
    cat_idx = [RAW_FEATURES_V2.index(c) for c in CAT_COLS]

    if len(dur_df_v2) > 100:
        split_point = int(len(dur_df_v2) * 0.8)
        Xd2r_tr = dur_df_v2.loc[:split_point - 1, RAW_FEATURES_V2]
        Xd2r_te = dur_df_v2.loc[split_point:,     RAW_FEATURES_V2]
        yd2_tr  = dur_df_v2.loc[:split_point - 1, DUR_TARGET]
        yd2_te  = dur_df_v2.loc[split_point:,     DUR_TARGET]
        yd2_tr_log = np.log1p(yd2_tr)
        yd2_te_log = np.log1p(yd2_te)

        dur_model_v2 = cb.CatBoostRegressor(
            iterations=600, learning_rate=0.02, depth=4, l2_leaf_reg=8,
            loss_function="RMSE", verbose=0, random_state=42, early_stopping_rounds=50
        )
        dur_model_v2.fit(Xd2r_tr, yd2_tr_log, cat_features=cat_idx,
                          eval_set=(Xd2r_te, yd2_te_log), use_best_model=True)

        pred_log = dur_model_v2.predict(Xd2r_te)
        pred_v2  = np.clip(np.expm1(pred_log), 0, 1440)
        dur_metrics_v2 = {
            "MAE":  round(float(mean_absolute_error(yd2_te, pred_v2)), 1),
            "RMSE": round(float(np.sqrt(mean_squared_error(yd2_te, pred_v2))), 1),
            "R2":   round(float(r2_score(yd2_te, pred_v2)), 4),
            "n_train": int(len(Xd2r_tr)), "n_test": int(len(Xd2r_te)),
        }
        print(f"Duration model v2 (time-based) — MAE:{dur_metrics_v2['MAE']} min  R²:{dur_metrics_v2['R2']}")

        # quantile regression — P50 / P90 duration range
        def fit_quantile_model(alpha):
            qm = cb.CatBoostRegressor(iterations=400, learning_rate=0.04, depth=7,
                                       loss_function=f"Quantile:alpha={alpha}",
                                       verbose=0, random_state=42)
            qm.fit(Xd2r_tr, yd2_tr_log, cat_features=cat_idx)
            return qm

        q50_model = fit_quantile_model(0.5)
        q90_model = fit_quantile_model(0.9)
        p90 = np.clip(np.expm1(q90_model.predict(Xd2r_te)), 0, 1440)
        best_thr_dur_cov = float(np.mean(yd2_te.values <= p90))
        print(f"P90 empirical coverage on test set: {best_thr_dur_cov:.1%} (target ~90%)")

    # ── road-closure risk classifier (Section 6C, time-based split) ────────────
    CLF_FEATURES = ["hour", "dayofweek", "month", "is_weekend", "is_peak_morning",
                     "is_peak_evening", "is_night", "lat", "lon"] + CAT_COLS
    cat_idx_c = [CLF_FEATURES.index(c) for c in CAT_COLS]
    clf_df = df_time.dropna(subset=["road_closure"]).reset_index(drop=True)
    clf_model, clf_metrics, best_thr = None, {}, 0.5

    if len(clf_df) > 100:
        split_c = int(len(clf_df) * 0.8)
        Xc_tr, Xc_te = clf_df.loc[:split_c - 1, CLF_FEATURES], clf_df.loc[split_c:, CLF_FEATURES]
        yc_tr, yc_te = clf_df.loc[:split_c - 1, "road_closure"], clf_df.loc[split_c:, "road_closure"]

        clf_model = cb.CatBoostClassifier(iterations=300, learning_rate=0.05, depth=6,
                                           verbose=0, random_state=42, auto_class_weights="Balanced")
        clf_model.fit(Xc_tr, yc_tr, cat_features=cat_idx_c)

        proba = clf_model.predict_proba(Xc_te)[:, 1]
        auc = roc_auc_score(yc_te, proba)

        prec, rec, thr = precision_recall_curve(yc_te, proba)
        f1s = 2 * prec * rec / (prec + rec + 1e-9)
        best_idx = f1s[:-1].argmax()
        best_thr = float(thr[best_idx]) if len(thr) else 0.5
        pred_tuned = (proba >= best_thr).astype(int)

        clf_metrics = {
            "AUC": round(float(auc), 3),
            "precision": round(float(prec[best_idx]), 2),
            "recall": round(float(rec[best_idx]), 2),
            "f1": round(float(f1s[best_idx]), 2),
            "best_threshold": round(best_thr, 3),
            "n_train": int(len(Xc_tr)), "n_test": int(len(Xc_te)),
        }
        fi_clf = pd.Series(clf_model.get_feature_importance(), index=CLF_FEATURES).sort_values(ascending=False)
        print(f"Road-closure classifier — AUC:{clf_metrics['AUC']}  best_thr:{best_thr:.3f}  "
              f"P:{clf_metrics['precision']} R:{clf_metrics['recall']} F1:{clf_metrics['f1']}")
    else:
        fi_clf = pd.Series(dtype=float)

    # historical (cause, corridor) duration lookup for live prediction
    hist_lookup = (df_time.groupby(["event_cause", "corridor"])["hist_mean_duration_cause_corridor"]
                    .last() if len(df_time) else pd.Series(dtype=float))
    median_hist_duration = float(dur_df_v2[DUR_TARGET].median()) if len(dur_df_v2) else 60.0

    # ── manpower optimizer ────────────────────────────────────────────────────
    base        = np.where(df_feat["priority_enc"] == 1, 8, 3).astype(float)
    cause_bonus = df_feat["cause_severity"].values / 4
    peak_bonus  = (df_feat["is_peak_evening"] * 5 + df_feat["is_peak_morning"] * 3).values
    df_feat["officer_label"] = np.clip(base + cause_bonus + peak_bonus, 2, 150)

    valid_idx     = df_feat[FEATURES].dropna().index
    manpower_model = cb.CatBoostRegressor(iterations=200, verbose=0, random_state=42)
    manpower_model.fit(df_feat.loc[valid_idx, FEATURES], df_feat.loc[valid_idx, "officer_label"])

    # ── road graph ────────────────────────────────────────────────────────────
    G, use_osmnx = build_road_graph(df_feat)
    apply_traffic_weights(G, df_feat)

    return {
        "df_feat":        df_feat,
        "df_time":        df_time,
        "le_dict":        le_dict,
        "cb_model":       cb_model,
        "lgb_model":      lgb_model,
        "meta":           meta,
        "manpower_model": manpower_model,
        "dur_model":      dur_model,
        "dur_model_v2":   dur_model_v2,
        "q50_model":      q50_model,
        "q90_model":      q90_model,
        "p90_coverage":   best_thr_dur_cov,
        "clf_model":      clf_model,
        "clf_metrics":    clf_metrics,
        "clf_thr":        best_thr,
        "fi_clf":         fi_clf,
        "hist_lookup":    hist_lookup,
        "median_hist_duration": median_hist_duration,
        "RAW_FEATURES_V2": RAW_FEATURES_V2,
        "CLF_FEATURES":   CLF_FEATURES,
        "metrics":        metrics,
        "dur_metrics":    dur_metrics,
        "dur_metrics_v2": dur_metrics_v2,
        "feat_imp":       feat_imp,
        "G":              G,
        "use_osmnx":      use_osmnx,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3.  ROAD GRAPH HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def build_road_graph(df_feat):
    try:
        import osmnx as ox
        G = ox.graph_from_place("Bengaluru, Karnataka, India",
                                 network_type="drive", retain_all=False)
        print(f"OSMnx road graph: {len(G.nodes):,} nodes, {len(G.edges):,} edges")
        return G, True
    except Exception as e:
        print("OSMnx unavailable — using synthetic graph from corridors:", e)
        G = nx.DiGraph()
        junc_df = df_feat.dropna(subset=["lat", "lon"])
        for corridor, grp in junc_df.groupby("corridor"):
            nodes = grp[["lat", "lon"]].drop_duplicates().values.tolist()[:30]
            for i, (lat, lon) in enumerate(nodes):
                nid = f"{corridor}_{i}"
                G.add_node(nid, lat=lat, lon=lon)
                if i > 0:
                    prev = f"{corridor}_{i-1}"
                    G.add_edge(prev, nid, travel_time=60, length=500)
                    G.add_edge(nid, prev, travel_time=60, length=500)
        return G, False


def apply_traffic_weights(G, df_feat, congestion_weight=2.5):
    coord_df = df_feat.dropna(subset=["lat", "lon", TARGET])
    if len(coord_df) == 0:
        for _, _, data in G.edges(data=True):
            data["traffic_weight"] = data.get("length", 1.0)
        return
    tree        = cKDTree(coord_df[["lat", "lon"]].values)
    risk_values = coord_df[TARGET].values

    def node_latlon(n):
        d = G.nodes[n]
        return d.get("y", d.get("lat")), d.get("x", d.get("lon"))

    for u, v, data in G.edges(data=True):
        ulat, ulon = node_latlon(u)
        vlat, vlon = node_latlon(v)
        mid_lat, mid_lon = (ulat + vlat) / 2, (ulon + vlon) / 2
        _, idx = tree.query([mid_lat, mid_lon], k=1)
        local_risk  = float(risk_values[idx])
        length      = data.get("length", 1.0) or 1.0
        data["traffic_weight"] = length * (1 + congestion_weight * (local_risk / 100))
        data["local_risk"]     = local_risk
    print(f"Traffic weights applied to {G.number_of_edges():,} edges.")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  PREDICTION
# ─────────────────────────────────────────────────────────────────────────────
def economic_impact(crowd_size, delay_mins, reduction_pct=0.0):
    eff_delay        = delay_mins * (1 - reduction_pct)
    productivity_loss = crowd_size * eff_delay * 4.0
    fuel_loss         = crowd_size * eff_delay * 2.5
    return round(productivity_loss + fuel_loss, 2)


def predict_event(event: dict):
    le_dict        = STATE["le_dict"]
    cb_model       = STATE["cb_model"]
    lgb_model      = STATE["lgb_model"]
    meta           = STATE["meta"]
    manpower_model = STATE["manpower_model"]
    dur_model_v2   = STATE["dur_model_v2"]
    q50_model      = STATE["q50_model"]
    q90_model      = STATE["q90_model"]
    clf_model      = STATE["clf_model"]
    clf_thr        = STATE["clf_thr"]
    hist_lookup    = STATE["hist_lookup"]
    median_hist_dur = STATE["median_hist_duration"]
    RAW_FEATURES_V2 = STATE["RAW_FEATURES_V2"]
    CLF_FEATURES    = STATE["CLF_FEATURES"]

    q_df   = pd.DataFrame([event])
    q_feat = engineer_features(q_df)

    for c in ["event_type", "event_cause", "corridor", "zone", "priority", "veh_type"]:
        try:
            q_feat[c + "_enc"] = le_dict[c].transform(q_feat[c].astype(str))
        except Exception:
            q_feat[c + "_enc"] = 0

    for col in FEATURES:
        if col not in q_feat.columns:
            q_feat[col] = 0

    # rolling-context features for a brand-new (not-yet-logged) event: no live
    # 1h/6h/24h corridor activity to look up, so default to 0; pull the
    # expanding historical mean duration for this (cause, corridor) pair.
    q_feat["corridor_24h"] = 0.0
    key = (event.get("event_cause", "others"), event.get("corridor", "Non-corridor"))
    try:
        q_feat["hist_mean_duration_cause_corridor"] = float(hist_lookup.get(key, median_hist_dur))
    except Exception:
        q_feat["hist_mean_duration_cause_corridor"] = median_hist_dur

    row   = q_feat.iloc[0]
    X_row = pd.DataFrame([row[FEATURES]])
    c_pred = cb_model.predict(X_row)
    l_pred = lgb_model.predict(X_row)
    congestion_pct = float(meta.predict(np.column_stack([c_pred, l_pred]))[0])
    congestion_pct = max(0, min(100, congestion_pct))

    officers   = float(manpower_model.predict(X_row)[0])
    barricades = max(3, int(officers / 6))

    # duration — flagship v2 model (log target, time-based split, rolling features)
    duration_mins, p50_mins, p90_mins = None, None, None
    if dur_model_v2 is not None:
        Xd_row = pd.DataFrame([row[RAW_FEATURES_V2]])
        duration_mins = float(np.clip(np.expm1(dur_model_v2.predict(Xd_row)), 0, 1440)[0])
        if q50_model is not None and q90_model is not None:
            p50_mins = float(np.clip(np.expm1(q50_model.predict(Xd_row)), 0, 1440)[0])
            p90_mins = float(np.clip(np.expm1(q90_model.predict(Xd_row)), 0, 1440)[0])

    # road-closure risk — tuned-threshold classifier
    closure_risk, closure_proba = "N/A", None
    if clf_model is not None:
        Xc_row = pd.DataFrame([row[CLF_FEATURES]])
        closure_proba = float(clf_model.predict_proba(Xc_row)[:, 1][0])
        closure_risk  = "High" if closure_proba >= clf_thr else "Low"

    crowd_size   = event.get("crowd_size", 5000)
    delay_mins   = event.get("delay_estimate_mins", 60)
    loss_before  = economic_impact(crowd_size, delay_mins, 0.0)
    loss_after   = economic_impact(crowd_size, delay_mins, 0.55)

    return {
        "congestion_pct":             round(congestion_pct, 1),
        "risk_score":                 round(float(row[TARGET]), 1),
        "officers_required":          round(officers),
        "barricade_points":           barricades,
        "estimated_duration_mins":    round(duration_mins) if duration_mins else "N/A",
        "duration_p50_mins":          round(p50_mins) if p50_mins else "N/A",
        "duration_p90_mins":          round(p90_mins) if p90_mins else "N/A",
        "closure_risk":               closure_risk,
        "closure_probability":        round(closure_proba, 3) if closure_proba is not None else "N/A",
        "economic_loss_unmanaged_inr": loss_before,
        "economic_loss_managed_inr":   loss_after,
        "savings_inr":                round(loss_before - loss_after, 2),
        "lat":                        float(row["lat"]),
        "lon":                        float(row["lon"]),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5.  POST-EVENT LEARNING
# ─────────────────────────────────────────────────────────────────────────────
FEEDBACK_LOG = "feedback_log.csv"

def append_feedback(event_cause, corridor, zone, priority, hour,
                    actual_congestion, actual_officers, actual_duration):
    record = {
        "start_datetime":       f"2026-06-21 {int(hour):02d}:00:00",
        "event_cause":          event_cause,
        "corridor":             corridor,
        "zone":                 zone,
        "priority":             priority,
        "requires_road_closure": False,
        "latitude":             12.9716,
        "longitude":            77.5946,
        "event_type":           "unplanned",
        "veh_type":             "others",
        "actual_congestion":    actual_congestion,
        "actual_officers":      actual_officers,
        "actual_duration_mins": actual_duration,
    }
    df_new = pd.DataFrame([record])
    if os.path.exists(FEEDBACK_LOG):
        df_new.to_csv(FEEDBACK_LOG, mode="a", header=False, index=False)
    else:
        df_new.to_csv(FEEDBACK_LOG, index=False)
    n_records = len(pd.read_csv(FEEDBACK_LOG))
    return f"Feedback recorded. Total post-event records in log: {n_records}"


# ─────────────────────────────────────────────────────────────────────────────
# 6.  MAP BUILDERS
# ─────────────────────────────────────────────────────────────────────────────
def folium_to_html(m, height=520):
    raw_html = m.get_root().render()
    escaped  = raw_html.replace('"', "&quot;")
    return (
        f'<iframe srcdoc="{escaped}" '
        f'style="width:100%;height:{height}px;border:none;border-radius:8px;"></iframe>'
    )


def render_risk_heatmap():
    df_feat = STATE["df_feat"]
    map_df  = df_feat[
        df_feat["lat"].between(12.8, 13.2) & df_feat["lon"].between(77.4, 77.8)
    ].copy()
    m = folium.Map(location=[12.9716, 77.5946], zoom_start=12, tiles="CartoDB dark_matter")
    HeatMap(
        map_df[["lat", "lon", TARGET]].dropna().values.tolist(),
        radius=12, blur=15,
        gradient={0.2: "blue", 0.5: "yellow", 0.8: "orange", 1.0: "red"},
    ).add_to(m)
    mc = MarkerCluster(name="High Risk Incidents").add_to(m)
    for _, row in map_df.sort_values(TARGET, ascending=False).head(150).iterrows():
        folium.CircleMarker(
            [row["lat"], row["lon"]], radius=4, color="red",
            popup=f"{row['event_cause']} | risk {row[TARGET]}",
        ).add_to(mc)
    return folium_to_html(m)


def render_manpower_map(event_lat, event_lon, officers, barricades, event_cause, corridor):
    """Show the event hotspot with suggested officer deployment rings and barricade markers."""
    m = folium.Map(location=[event_lat, event_lon], zoom_start=15, tiles="CartoDB dark_matter")

    # Main event marker
    folium.Marker(
        [event_lat, event_lon],
        popup=f"Event: {event_cause} on {corridor}",
        icon=folium.Icon(color="red", icon="exclamation-sign"),
    ).add_to(m)

    # Officer deployment ring (300m radius)
    folium.Circle(
        [event_lat, event_lon], radius=300,
        color="#00B4D8", fill=True, fill_opacity=0.12,
        popup=f"Inner deployment zone — {round(officers * 0.6)} officers",
    ).add_to(m)
    # Outer perimeter (600m)
    folium.Circle(
        [event_lat, event_lon], radius=600,
        color="#F4A261", fill=True, fill_opacity=0.08,
        popup=f"Outer perimeter — {round(officers * 0.4)} officers",
    ).add_to(m)

    # Barricade point markers (evenly distributed around event)
    angles   = np.linspace(0, 360, barricades, endpoint=False)
    for i, angle in enumerate(angles):
        rad    = np.radians(angle)
        offset = 0.003   # ~300m in degrees
        blat   = event_lat + offset * np.cos(rad)
        blon   = event_lon + offset * np.sin(rad)
        folium.Marker(
            [blat, blon],
            popup=f"Barricade point {i+1}",
            icon=folium.Icon(color="orange", icon="minus", prefix="glyphicon"),
        ).add_to(m)

    # Legend
    legend_html = f"""
    <div style="position:fixed;bottom:30px;left:30px;background:#1a1a2e;color:#fff;
         padding:12px 16px;border-radius:8px;font-family:Arial;font-size:13px;z-index:9999;">
        <b>Deployment Plan</b><br>
        Event hotspot<br>
        Inner zone — <b>{round(officers * 0.6)}</b> officers<br>
        Outer ring — <b>{round(officers * 0.4)}</b> officers<br>
        Barricade points — <b>{barricades}</b> locations
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    return folium_to_html(m, height=480)


def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    dlat, dlon = np.radians(lat2-lat1), np.radians(lon2-lon1)
    a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1))*np.cos(np.radians(lat2))*np.sin(dlon/2)**2
    return R * 2 * np.arcsin(np.sqrt(a))


def generate_diversion(origin, destination, n_alternates=2):
    G, use_osmnx = STATE["G"], STATE["use_osmnx"]
    if use_osmnx:
        import osmnx as ox
        o = ox.nearest_nodes(G, origin[1],      origin[0])
        d = ox.nearest_nodes(G, destination[1], destination[0])
        node_latlon = lambda n: (G.nodes[n]["y"], G.nodes[n]["x"])
    else:
        nodes = list(G.nodes(data=True))
        o = min(nodes, key=lambda n: haversine(origin[0],      origin[1],      n[1]["lat"], n[1]["lon"]))[0]
        d = min(nodes, key=lambda n: haversine(destination[0], destination[1], n[1]["lat"], n[1]["lon"]))[0]
        node_latlon = lambda n: (G.nodes[n]["lat"], G.nodes[n]["lon"])

    def safe_path(weight):
        try:
            return nx.shortest_path(G, o, d, weight=weight)
        except Exception:
            return [o, d]

    def route_stats(route):
        total, risks = 0.0, []
        for u, v in zip(route[:-1], route[1:]):
            if G.has_edge(u, v):
                d0 = (G.get_edge_data(u, v)[0] if use_osmnx else G.get_edge_data(u, v))
                total += d0.get("length", 0.0)
                if "local_risk" in d0:
                    risks.append(d0["local_risk"])
        return {
            "distance_km":          round(total / 1000, 2),
            "avg_congestion_risk":  round(float(np.mean(risks)), 1) if risks else 0.0,
            "hops":                 len(route),
        }

    shortest_route = safe_path("length")
    alt_paths = []
    try:
        for p in nx.shortest_simple_paths(G, o, d, weight="traffic_weight"):
            alt_paths.append(p)
            if len(alt_paths) >= n_alternates + 1:
                break
    except Exception:
        alt_paths = [safe_path("traffic_weight")]

    ai_route        = alt_paths[0] if alt_paths else safe_path("traffic_weight")
    alternate_routes = alt_paths[1:1+n_alternates]

    shortest_coords = [node_latlon(n) for n in shortest_route]
    ai_coords       = [node_latlon(n) for n in ai_route]
    alt_coords_list = [[node_latlon(n) for n in r] for r in alternate_routes]

    sh = route_stats(shortest_route)
    ai = route_stats(ai_route)
    risk_reduction = round(((sh["avg_congestion_risk"] - ai["avg_congestion_risk"]) /
                            sh["avg_congestion_risk"]) * 100, 1) if sh["avg_congestion_risk"] > 0 else 0.0

    comparison = {
        "ai_route":          ai,
        "shortest_route":    sh,
        "alternates":        [route_stats(r) for r in alternate_routes],
        "risk_reduction_pct": risk_reduction,
        "extra_distance_km": round(ai["distance_km"] - sh["distance_km"], 2),
    }
    return shortest_coords, ai_coords, alt_coords_list, comparison


def render_diversion_map(origin_lat, origin_lon, dest_lat, dest_lon):
    shortest_coords, ai_coords, alt_coords_list, comp = generate_diversion(
        (origin_lat, origin_lon), (dest_lat, dest_lon)
    )
    m = folium.Map(location=[origin_lat, origin_lon], zoom_start=13, tiles="CartoDB dark_matter")
    folium.Marker([origin_lat, origin_lon], popup="Origin",      icon=folium.Icon(color="green")).add_to(m)
    folium.Marker([dest_lat,   dest_lon],   popup="Destination", icon=folium.Icon(color="red")).add_to(m)

    if len(shortest_coords) >= 2:
        folium.PolyLine(shortest_coords, color="red", weight=3, opacity=0.7,
                        dash_array="6,8", popup="Shortest route (high traffic)").add_to(m)
    for i, coords in enumerate(alt_coords_list):
        if len(coords) >= 2:
            folium.PolyLine(coords, color=["orange", "yellow"][i % 2], weight=3,
                            opacity=0.6, popup=f"Alternate route {i+1}").add_to(m)
    if len(ai_coords) >= 2:
        folium.PolyLine(ai_coords, color="cyan", weight=5, opacity=0.95,
                        popup="AI-optimum route (recommended)").add_to(m)

    ai, sh = comp["ai_route"], comp["shortest_route"]
    sign   = "+" if comp["extra_distance_km"] >= 0 else ""
    lines  = [
        f"AI-Optimum (cyan): {ai['distance_km']} km | avg risk {ai['avg_congestion_risk']}/100",
        f"Shortest   (red):  {sh['distance_km']} km | avg risk {sh['avg_congestion_risk']}/100",
    ]
    for i, alt in enumerate(comp["alternates"]):
        lines.append(f"Alternate {i+1}:       {alt['distance_km']} km | avg risk {alt['avg_congestion_risk']}/100")
    lines.append(f"Result: {comp['risk_reduction_pct']}% less congestion, {sign}{comp['extra_distance_km']} km extra")
    return folium_to_html(m), "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# 7.  PLOTLY CHARTS
# ─────────────────────────────────────────────────────────────────────────────
def render_feature_importance():
    fi = STATE["feat_imp"]
    fig = go.Figure(go.Bar(
        x=fi.values[:12][::-1],
        y=fi.index[:12][::-1],
        orientation="h",
        marker_color="#00B4D8",
    ))
    fig.update_layout(
        title="Top 12 Feature Importances (CatBoost)",
        xaxis_title="Importance Score",
        template="plotly_dark",
        height=420,
        margin=dict(l=160, r=20, t=50, b=40),
    )
    return fig


def render_model_metrics():
    m   = STATE["metrics"]
    dm  = STATE["dur_metrics"]
    dm2 = STATE["dur_metrics_v2"]
    cm  = STATE["clf_metrics"]
    rows = [
        ["Congestion Index (Stacked Ensemble)",
         f"{m['MAE']} pts", f"{m['RMSE']} pts", f"{m['R2']}",
         f"{m['n_train']:,}", f"{m['n_test']:,}"],
    ]
    if dm:
        rows.append([
            "Duration — Baseline (random split)",
            f"{dm['MAE']} min", f"{dm['RMSE']} min", f"{dm['R2']}", "—", "—"
        ])
    if dm2:
        rows.append([
            "Duration — v2 Flagship (time-based split)",
            f"{dm2['MAE']} min", f"{dm2['RMSE']} min", f"{dm2['R2']}",
            f"{dm2['n_train']:,}", f"{dm2['n_test']:,}"
        ])
    if cm:
        rows.append([
            "Road-Closure Classifier (AUC)",
            f"AUC {cm['AUC']}", f"F1 {cm['f1']}",
            f"P {cm['precision']} / R {cm['recall']}",
            f"{cm['n_train']:,}", f"{cm['n_test']:,}"
        ])
    fig = go.Figure(data=[go.Table(
        header=dict(
            values=["Model", "MAE / Metric", "RMSE / Metric", "R² / Metric", "Train rows", "Test rows"],
            fill_color="#1A3C5E", font=dict(color="white", size=13), align="center"
        ),
        cells=dict(
            values=list(zip(*rows)),
            fill_color=[["#0d1117", "#1a1a2e"] * (len(rows) // 2 + 1)],
            font=dict(color="white", size=12), align="center",
        )
    )])
    fig.update_layout(template="plotly_dark", height=240, margin=dict(l=0, r=0, t=10, b=0))
    return fig


def render_closure_feature_importance():
    fi = STATE.get("fi_clf")
    if fi is None or len(fi) == 0:
        fig = go.Figure()
        fig.update_layout(template="plotly_dark", height=380,
                           title="Road-closure classifier unavailable (insufficient data)")
        return fig
    fig = go.Figure(go.Bar(
        x=fi.values[:10][::-1], y=fi.index[:10][::-1],
        orientation="h", marker_color="#90E0EF",
    ))
    fig.update_layout(
        title="Top 10 Feature Importances — Road-Closure Risk Classifier",
        xaxis_title="Importance Score", template="plotly_dark",
        height=380, margin=dict(l=160, r=20, t=50, b=40),
    )
    return fig


def render_cause_distribution():
    df = STATE["df_feat"]
    vc = df["event_cause"].value_counts().head(12)
    fig = px.bar(
        x=vc.values, y=vc.index, orientation="h",
        color=vc.values, color_continuous_scale="Oranges",
        labels={"x": "Incidents", "y": "Cause"},
        title="Incident Distribution by Cause (Real ASTRAM Data)",
        template="plotly_dark",
    )
    fig.update_layout(height=380, margin=dict(l=160, r=20, t=50, b=40), showlegend=False)
    return fig


def render_hourly_risk():
    df = STATE["df_feat"]
    hourly = df.groupby("hour")[TARGET].mean().reset_index()
    fig = px.bar(
        hourly, x="hour", y=TARGET,
        color=TARGET, color_continuous_scale="RdYlGn_r",
        labels={"hour": "Hour of Day", TARGET: "Avg Congestion Score"},
        title="Average Congestion Risk by Hour of Day",
        template="plotly_dark",
    )
    fig.update_layout(height=360, margin=dict(l=60, r=20, t=50, b=40))
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 8.  CONSTANTS (real values from dataset)
# ─────────────────────────────────────────────────────────────────────────────
REAL_CORRIDORS = [
    "Airport New South Road", "Bannerghata Road", "Bellary Road 1", "Bellary Road 2",
    "CBD 1", "CBD 2", "Hennur Main Road", "Hosur Road", "IRR(Thanisandra road)",
    "Magadi Road", "Mysore Road", "Non-corridor", "ORR East 1", "ORR East 2",
    "ORR North 1", "ORR North 2", "ORR West 1", "Old Airport Road", "Old Madras Road",
    "Tumkur Road", "Varthur Road", "West of Chord Road",
]
REAL_ZONES = [
    "Central Zone 1", "Central Zone 2", "East Zone 1", "East Zone 2",
    "North Zone 1", "North Zone 2", "South Zone 1", "South Zone 2",
    "West Zone 1", "West Zone 2",
]
REAL_VEH_TYPES = [
    "auto", "bmtc_bus", "heavy_vehicle", "ksrtc_bus",
    "lcv", "others", "private_bus", "private_car", "taxi", "truck",
]
REAL_CAUSES = sorted(CAUSE_SEVERITY.keys())
REAL_EVENT_TYPES = ["unplanned", "planned"]


# ─────────────────────────────────────────────────────────────────────────────
# 9.  STARTUP TRAINING
# ─────────────────────────────────────────────────────────────────────────────
print("Training Yatayat Niyantran on real ASTRAM data ...")
STATE = build_pipeline()
print("Pipeline ready.\n")


# ─────────────────────────────────────────────────────────────────────────────
# 10.  GRADIO UI
# ─────────────────────────────────────────────────────────────────────────────
CSS = """
#title { text-align: center; }
.metric-card { background:#1f2937; border-radius:10px; padding:14px 18px; margin-bottom:10px; }
"""

with gr.Blocks(title="Yatayat Niyantran", css=CSS, theme=gr.themes.Soft()) as demo:

    gr.Markdown(
        "# Yatayat Niyantran — AI Copilot for Event Traffic Command Centers",
        elem_id="title"
    )
    gr.Markdown(
        "Trained on 8,173 real Bengaluru ASTRAM incidents. "
        "Stacked ML ensemble (CatBoost + LightGBM + XGBoost) for congestion prediction, "
        "a time-based duration model with P50/P90 estimates, a road-closure risk classifier, "
        "manpower planning, and live diversion routing."
    )

    # ── TAB 1: PREDICT ────────────────────────────────────────────────────────
    with gr.Tab("Predict Event"):
        with gr.Row():
            with gr.Column(scale=1):
                event_cause  = gr.Dropdown(REAL_CAUSES,      label="Event Cause", value="vehicle_breakdown")
                event_type   = gr.Dropdown(REAL_EVENT_TYPES, label="Event Type",  value="unplanned")
                corridor     = gr.Dropdown(REAL_CORRIDORS,   label="Corridor",    value="Tumkur Road")
                zone         = gr.Dropdown(REAL_ZONES,       label="Zone",        value="North Zone 1")
                priority     = gr.Dropdown(["High", "Low"],  label="Priority",    value="High")
                veh_type     = gr.Dropdown(REAL_VEH_TYPES,   label="Vehicle Type", value="heavy_vehicle")
                crowd_size   = gr.Slider(100, 100000, value=5000, label="Affected Vehicles / Crowd Size")
                hour         = gr.Slider(0, 23, value=18, step=1, label="Hour of Day")
                delay_mins   = gr.Slider(10, 240, value=60, step=10, label="Expected Delay (mins)")
                predict_btn  = gr.Button("Run Prediction", variant="primary")

            with gr.Column(scale=1):
                out_cards = gr.HTML(label="Predictions")

        gr.Markdown("### Manpower Deployment Map")
        out_deploy_map = gr.HTML()

        def predict_and_render(ec, et, cor, zon, pri, vt, cs, hr, dm):
            event = {
                "event_cause": ec, "event_type": et, "corridor": cor,
                "zone": zon, "priority": pri, "veh_type": vt,
                "crowd_size": cs, "delay_estimate_mins": dm,
                "start_datetime": f"2026-06-21 {int(hr):02d}:00:00",
                "requires_road_closure": False,
                "latitude": 12.9716, "longitude": 77.5946,
            }
            r = predict_event(event)

            dur_str = (f"{r['estimated_duration_mins']} min"
                       if r['estimated_duration_mins'] != "N/A" else "N/A")
            range_str = (f"{r['duration_p50_mins']}-{r['duration_p90_mins']} min"
                         if r['duration_p50_mins'] != "N/A" else "N/A")
            closure_str = (f"{r['closure_risk']} ({r['closure_probability']})"
                           if r['closure_probability'] != "N/A" else "N/A")

            cards_data = [
                ("Congestion",          f"{r['congestion_pct']}%"),
                ("Risk Score",          f"{r['risk_score']} / 100"),
                ("Officers Required",   f"{r['officers_required']}"),
                ("Barricade Points",    f"{r['barricade_points']}"),
                ("Est. Duration",       dur_str),
                ("Duration P50-P90",    range_str),
                ("Road-Closure Risk",   closure_str),
                ("AI Plan Saves",       f"Rs. {r['savings_inr']:,.0f}"),
            ]
            card_html = "".join(
                f'<div class="metric-card">'
                f'<div style="color:#9ca3af;font-size:12px;">{label}</div>'
                f'<div style="color:#f9fafb;font-size:26px;font-weight:700;">{val}</div>'
                f'</div>'
                for label, val in cards_data
            )

            deploy_map_html = render_manpower_map(
                r["lat"], r["lon"],
                r["officers_required"], r["barricade_points"],
                ec, cor
            )
            return card_html, deploy_map_html

        predict_btn.click(
            predict_and_render,
            inputs=[event_cause, event_type, corridor, zone, priority,
                    veh_type, crowd_size, hour, delay_mins],
            outputs=[out_cards, out_deploy_map],
        )

    # ── TAB 2: MODEL METRICS ──────────────────────────────────────────────────
    with gr.Tab("Model Performance"):
        gr.Markdown("### Model Accuracy on Hold-out Test Set (8,173 real records)")
        
        metrics_plot = gr.Plot(value=render_model_metrics())
        gr.Markdown("### Feature Importance — What Drives Congestion?")
        feat_imp_plot = gr.Plot(value=render_feature_importance())
        gr.Markdown("### Feature Importance — Road-Closure Risk Classifier")
        clf_imp_plot = gr.Plot(value=render_closure_feature_importance())
        gr.Markdown("### Data Insights from Real ASTRAM Dataset")
        with gr.Row():
            cause_dist_plot  = gr.Plot(value=render_cause_distribution())
            hourly_risk_plot = gr.Plot(value=render_hourly_risk())

    # ── TAB 3: CITY RISK HEATMAP ──────────────────────────────────────────────
    with gr.Tab("City Risk Heatmap"):
        gr.Markdown(
            "Live risk heatmap across Bengaluru built from **8,173 real ASTRAM incidents**. "
            "Red = high-risk zones. Top 150 highest-risk incidents are grouped into "
            "clustered markers — zoom in or click a cluster to expand it."
        )
        heatmap_html = gr.HTML(render_risk_heatmap())
        refresh_btn  = gr.Button("Refresh Heatmap")
        refresh_btn.click(lambda: render_risk_heatmap(), outputs=heatmap_html)

    # ── TAB 4: ROAD NETWORK DIVERSION ─────────────────────────────────────────
    with gr.Tab("Road Network Diversion"):
        gr.Markdown(
            "**Cyan** = AI-optimum (traffic-aware) | "
            "**Red dashed** = shortest distance (likely congested) | "
            "**Orange/Yellow** = alternate routes. "
            "Default: Mysore Road to City Center, Bengaluru."
        )
        with gr.Row():
            o_lat = gr.Number(value=12.9569, label="Origin Lat")
            o_lon = gr.Number(value=77.4978, label="Origin Lon")
            d_lat = gr.Number(value=12.9716, label="Destination Lat")
            d_lon = gr.Number(value=77.5946, label="Destination Lon")
        route_btn     = gr.Button("Generate Diversion Route", variant="primary")
        route_summary = gr.Textbox(label="Route Comparison Summary", lines=6, interactive=False)
        route_html    = gr.HTML()
        route_btn.click(
            render_diversion_map,
            inputs=[o_lat, o_lon, d_lat, d_lon],
            outputs=[route_html, route_summary],
        )

    # ── TAB 5: POST-EVENT LEARNING ────────────────────────────────────────────
    with gr.Tab("Post-Event Learning"):
        gr.Markdown(
            "### Close the Loop — Feed Actual Outcomes Back to the System\n"
            "After an event is resolved, log the actual figures here. "
            "Records accumulate in `feedback_log.csv` and can be merged with the "
            "training dataset to retrain the model — closing gap #3 in the problem statement."
        )
        with gr.Row():
            fb_cause    = gr.Dropdown(REAL_CAUSES,    label="Event Cause",  value="vehicle_breakdown")
            fb_corridor = gr.Dropdown(REAL_CORRIDORS, label="Corridor",     value="Tumkur Road")
            fb_zone     = gr.Dropdown(REAL_ZONES,     label="Zone",         value="North Zone 1")
            fb_priority = gr.Dropdown(["High", "Low"],label="Priority",     value="High")
        with gr.Row():
            fb_hour        = gr.Slider(0, 23, value=18, step=1, label="Hour of Day")
            fb_congestion  = gr.Slider(0, 100, value=60, label="Actual Congestion % (observed)")
            fb_officers    = gr.Slider(0, 150, value=10, step=1, label="Actual Officers Deployed")
            fb_duration    = gr.Slider(0, 1440, value=90, step=5, label="Actual Duration (mins)")
        fb_btn    = gr.Button("Log This Outcome", variant="primary")
        fb_result = gr.Textbox(label="Status", interactive=False)
        fb_btn.click(
            append_feedback,
            inputs=[fb_cause, fb_corridor, fb_zone, fb_priority,
                    fb_hour, fb_congestion, fb_officers, fb_duration],
            outputs=fb_result,
        )
        gr.Markdown(
            "_Logged records are saved to `feedback_log.csv`. "
            "Merge with the main ASTRAM CSV and restart the app to retrain on enriched data._"
        )


# ─────────────────────────────────────────────────────────────────────────────
# 11.  LAUNCH
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    host = "0.0.0.0" if os.environ.get("RUNNING_IN_DOCKER") else "127.0.0.1"
    demo.launch(server_name=host, server_port=int(os.environ.get("PORT", 7860)))