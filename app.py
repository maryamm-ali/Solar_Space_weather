"""
Space Weather & Satellite Solar Array Telemetry Analytics
Streamlit GUI wrapping the full reproducible pipeline from Solar_Space_Weather_Challenge.ipynb
"""

import io
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from scipy.stats import rankdata
from sklearn.compose import TransformedTargetRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Page Config & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Space Weather & Solar Array Analytics",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 12px 16px;
    }
    @media (prefers-color-scheme: dark) {
        div[data-testid="stMetric"] {
            background-color: #1e293b;
            border: 1px solid #334155;
        }
    }
    .verdict-box {
        padding: 1rem 1.2rem;
        border-left: 4px solid #2a6fbb;
        background-color: rgba(42, 111, 187, 0.08);
        border-radius: 6px;
        margin: 0.75rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

SEED = 42
SENTINELS = [-100000, -999.9, -1000]
COL = {
    "Persistence": "#999999",
    "Seasonal-naive 90 min": "#d4ac0d",
    "Ridge": "#2a6fbb",
    "LightGBM": "#1e8449",
    "MLP": "#b03a2e",
}
POWER_COLS = [
    "Panel1_Voltage_V",
    "Panel1_Current_A",
    "Panel1_Power_W",
    "Panel2_Voltage_V",
    "Panel2_Current_A",
    "Panel2_Power_W",
    "Total_Solar_Power_W",
]
PWR_LAGS = (1, 2, 3, 6, 12, 18, 19)
SW_VARS = ["SYM_H", "AE", "SW_speed", "SW_density", "Bz", "log_P10", "log_E2_0"]
SW_LAGS = (1, 6, 36)
ORB_HARM = (1, 2, 3)


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def compute_acf(x, nlags=24):
    """Simple sample autocorrelation without requiring statsmodels."""
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    var = np.dot(x, x)
    if var == 0:
        return np.zeros(nlags)
    return np.array([np.dot(x[k:], x[:-k]) / var for k in range(1, nlags + 1)])


def holm(p):
    p = np.asarray(p, dtype=float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(o):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def fit_epoch(sat1, t0, orbit_min=90.0, days=3):
    s = sat1.loc[: t0 + pd.Timedelta(f"{days}D"), "sunlit"]
    on = s.index[s.diff() == 1]
    tmin = (on - t0).total_seconds().to_numpy() / 60.0
    ang = 2 * np.pi * np.mod(tmin, orbit_min) / orbit_min
    return float((np.angle(np.exp(1j * ang).mean()) % (2 * np.pi)) / (2 * np.pi) * orbit_min)


def orbit_features(idx, t0, epoch, orbit_min=90.0, sun_min=45.0, step=5):
    tmin = (idx - t0).total_seconds().to_numpy() / 60.0
    ph = np.mod(tmin - epoch, orbit_min)
    f = pd.DataFrame(index=idx)
    f["orb_phase_min"] = ph
    ang = 2 * np.pi * ph / orbit_min
    for k in ORB_HARM:
        f[f"orb_sin{k}"] = np.sin(k * ang)
        f[f"orb_cos{k}"] = np.cos(k * ang)
    sub = np.stack([np.mod(tmin + j - epoch, orbit_min) < sun_min for j in range(step)], axis=1)
    f["sun_frac_pred"] = sub.mean(axis=1)
    return f


def build_features(d, t0, epoch, orbit_min=90.0, sun_min=45.0, step=5):
    y = d["Total_Solar_Power_W"]
    X = orbit_features(d.index, t0, epoch, orbit_min, sun_min, step)
    for L in PWR_LAGS:
        X[f"p_lag{L}"] = y.shift(L)
    X["p_roll3_mean"] = y.shift(1).rolling(3).mean()
    X["p_roll3_std"] = y.shift(1).rolling(3).std()
    X["sun_obs_lag1"] = d["sun_frac"].shift(1)
    for v in SW_VARS:
        if v in d.columns:
            for L in SW_LAGS:
                X[f"{v}_lag{L}"] = d[v].shift(L)
    if "SYM_H" in d.columns:
        X["dSYM_H_1h"] = d["SYM_H"].shift(1) - d["SYM_H"].shift(13)
    return X


def make_ridge(alpha=1.0):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def make_lgbm(**kw):
    p = dict(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        n_jobs=2,
        random_state=SEED,
        verbose=-1,
    )
    p.update(kw)
    return lgb.LGBMRegressor(**p)


def make_mlp(hidden=(64, 32), alpha=1e-3):
    return TransformedTargetRegressor(
        regressor=make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=hidden,
                alpha=alpha,
                learning_rate_init=2e-3,
                max_iter=300,
                random_state=SEED,
            ),
        ),
        transformer=StandardScaler(),
    )


def predict_clip(m, X):
    return np.clip(m.predict(X), 0, None)


def cv_scores(make_model, Xd, yd, cols, n_splits=5, return_oof=False):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    Xc = Xd[cols]
    oof = pd.Series(np.nan, index=Xc.index)
    rm = []
    for tr, te in tscv.split(Xc):
        m = make_model()
        m.fit(Xc.iloc[tr], yd.iloc[tr])
        p = predict_clip(m, Xc.iloc[te])
        oof.iloc[te] = p
        rm.append(np.sqrt(np.mean((p - yd.iloc[te].values) ** 2)))
    return (np.array(rm), oof) if return_oof else np.array(rm)


def metrics(y_true, y_pred, sunfrac):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    sunfrac = np.asarray(sunfrac)
    e = y_pred - y_true
    s = sunfrac == 1
    ec = sunfrac == 0
    tr = (sunfrac > 0) & (sunfrac < 1)
    return dict(
        MAE=np.mean(np.abs(e)),
        RMSE=np.sqrt(np.mean(e**2)),
        R2=r2_score(y_true, y_pred),
        MAE_sun=np.mean(np.abs(e[s])) if s.any() else np.nan,
        RMSE_sun=np.sqrt(np.mean(e[s] ** 2)) if s.any() else np.nan,
        MAE_transition=np.mean(np.abs(e[tr])) if tr.any() else np.nan,
        MAE_eclipse=np.mean(np.abs(e[ec])) if ec.any() else np.nan,
    )


def block_idx(n, rng, B=1000, L=18):
    nb = int(np.ceil(n / L))
    starts = rng.integers(0, n, size=(B, nb))
    return ((starts[:, :, None] + np.arange(L)[None, None, :]) % n).reshape(B, -1)[:, :n]


def dm_test(eA, eB, bw=18):
    d = eA**2 - eB**2
    n = len(d)
    dbar = d.mean()
    v = np.mean((d - dbar) ** 2)
    for k in range(1, bw + 1):
        v += 2 * (1 - k / (bw + 1)) * np.mean((d[k:] - dbar) * (d[:-k] - dbar))
    stat = dbar / np.sqrt(max(v, 1e-18) / n) * np.sqrt((n - 1) / n)
    return float(stat), float(2 * (1 - stats.t.cdf(abs(stat), df=n - 1)))


def fast_corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / denom) if denom > 0 else 0.0


def build_decision_log(chosen_set_name):
    return pd.DataFrame(
        [
            dict(
                section="Data prep",
                decision="Keep eclipse rows (≈0 W) and all satellite rows unchanged",
                alternatives="Treat eclipse zeros as missing / drop them",
                reason="Eclipse is a real physical state (50 mV, 0 A); dropping it would remove the dominant signal and break time continuity. No NaN/dup/gap/outlier found.",
                limitation="Telemetry looks unusually regular (exact 45/45 min, constant means) – limits generalisation.",
            ),
            dict(
                section="Data prep",
                decision="Define sunlit flag by Total power > threshold (default 0.5 W)",
                alternatives="Voltage threshold; current > 0",
                reason="Huge gap between modes (eclipse max 0 W vs sunlit min > 3 W) so threshold is insensitive.",
                limitation="",
            ),
            dict(
                section="Data prep",
                decision="Replace sentinels (-1e5, -999.9, -1000) by NaN; drop fully-empty columns E_8, E4_0",
                alternatives="Keep values; clip to zero; impute with 0",
                reason="Sentinels are missing-data codes; leaving them makes mean flux negative and ruins scaling/correlations.",
                limitation="Removed columns lose potential electron-flux channels.",
            ),
            dict(
                section="Data prep",
                decision="Drop rows without timestamp at end of space-weather sheet",
                alternatives="Rebuild timestamps by counting 5-min steps from first row",
                reason="Valid part skips some 5-min steps, so counting rows would misalign timestamps; rows lie outside satellite window.",
                limitation="None for overlapping window.",
            ),
            dict(
                section="Data prep",
                decision="Reindex to complete 5-min grid; interpolate gaps ≤ 15 min in time",
                alternatives="Forward-fill; drop rows; interpolate everything",
                reason="Space weather is smooth over 15 min; longer gaps would invent data.",
                limitation="Interpolated points are slightly smoother than reality.",
            ),
            dict(
                section="Integration",
                decision="Aggregate satellite to 5 min (mean, bin start label) and left-join space weather",
                alternatives="Up-sample space weather to 1 min",
                reason="Avoids inventing sub-5-min space-weather data; bin means conserve energy.",
                limitation="1-min eclipse entry/exit detail kept via sun_frac; bonus analysis uses 1-min data.",
            ),
            dict(
                section="Validation",
                decision="Chronological split: first 80% dev (walk-forward CV), last 20% final test",
                alternatives="Random K-fold / shuffled split",
                reason="Autocorrelated periodic telemetry; shuffling causes leakage.",
                limitation="Test window is mostly quiet; storms assessed via walk-forward OOF in dev.",
            ),
            dict(
                section="Features",
                decision="Use lags ≥ 1 bin for all past data; orbit epoch fitted on first 3 days only",
                alternatives="Concurrent SW and centred rolling windows",
                reason="Prevents data leakage; ephemeris is deterministic.",
                limitation="Concurrent SW effects tested separately in bonus analysis.",
            ),
            dict(
                section="Feature selection",
                decision=f"Final feature set = {chosen_set_name}",
                alternatives="All other candidate feature sets (A–F)",
                reason="Chosen by walk-forward CV + one-standard-error rule. SW features have ≈0 MI.",
                limitation="Conditional on this single month/orbit; SW tested up to 3 h lags.",
            ),
            dict(
                section="Modelling",
                decision="Reference = persistence, 90-min seasonal-naive, Ridge; advanced = LightGBM & MLP",
                alternatives="XGBoost/RF, SARIMAX, LSTM/GRU, SVR",
                reason="Two distinct inductive biases (trees vs smooth NN); seasonal-naive is the natural physical benchmark.",
                limitation="NN sensitive to seed; trees cannot extrapolate.",
            ),
            dict(
                section="Bonus",
                decision="Orbit-level analysis (sunlit means), TOST ±1% equivalence, circular-shift permutation nulls",
                alternatives="Correlate all 1-min samples; plain Pearson p-values",
                reason="Samples within an orbit are not independent; permutation preserves autocorrelation; TOST justifies negative result.",
                limitation="One satellite, one month, no panel temperature or attitude data.",
            ),
        ]
    )


# ---------------------------------------------------------------------------
# Cached Data Loading & Pipeline Steps
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading & cleaning telemetry + space weather data...")
def load_and_clean(sat_bytes, sw_bytes, sw_sheet, sun_thresh=0.5):
    sat_raw = pd.read_csv(io.BytesIO(sat_bytes))
    sw_raw = pd.read_excel(io.BytesIO(sw_bytes), sheet_name=sw_sheet)

    # Satellite cleaning & audit
    sat = sat_raw.copy()
    sat["timestamp"] = pd.to_datetime(sat["timestamp"], utc=True).astype("datetime64[ns, UTC]")
    sat = sat.set_index("timestamp").sort_index()
    dt = sat.index.to_series().diff().dropna()
    span_steps = len(pd.date_range(sat.index.min(), sat.index.max(), freq="1min"))
    audit_sat = pd.Series(
        {
            "rows": len(sat),
            "first_timestamp": str(sat.index.min()),
            "last_timestamp": str(sat.index.max()),
            "NaN_cells": int(sat.isna().sum().sum()),
            "duplicate_rows": int(sat.duplicated().sum()),
            "duplicate_timestamps": int(sat.index.duplicated().sum()),
            "monotonic_timestamps": bool(sat.index.is_monotonic_increasing),
            "missing_1min_steps": int(span_steps - len(sat)),
            "negative_values": int((sat < 0).sum().sum()),
        }
    )
    chk = pd.Series(
        {
            "max |Panel1_V - v_in_0/1000|": (sat.Panel1_Voltage_V - sat.v_in_0 / 1000).abs().max(),
            "max |Panel1_I - c_in_0/1000|": (sat.Panel1_Current_A - sat.c_in_0 / 1000).abs().max(),
            "max |Panel2_V - v_in_1/1000|": (sat.Panel2_Voltage_V - sat.v_in_1 / 1000).abs().max(),
            "max |Panel2_I - c_in_1/1000|": (sat.Panel2_Current_A - sat.c_in_1 / 1000).abs().max(),
            "max |P1 - V1*I1| (W)": (sat.Panel1_Power_W - sat.Panel1_Voltage_V * sat.Panel1_Current_A).abs().max(),
            "max |P2 - V2*I2| (W)": (sat.Panel2_Power_W - sat.Panel2_Voltage_V * sat.Panel2_Current_A).abs().max(),
            "max |Total - P1 - P2| (W)": (sat.Total_Solar_Power_W - sat.Panel1_Power_W - sat.Panel2_Power_W).abs().max(),
        }
    )
    sat["sunlit"] = (sat.Total_Solar_Power_W > sun_thresh).astype(int)

    # Space-weather cleaning
    sw = sw_raw.copy()
    sw.columns = [c.split(" (")[0] for c in sw.columns]
    sw = sw.rename(
        columns={
            "Proton density": "Proton_density",
            "Proton Temp": "Proton_temp",
            "BGSEc._1": "Bx",
            "BGSEc._2": "By",
            "BGSEc._3": "Bz",
        }
    )
    sw["time"] = pd.to_datetime(sw["time"], utc=True, errors="coerce")
    no_time = sw["time"].isna()
    sentinel_before = sw.drop(columns="time").isin(SENTINELS).sum()
    p10_raw = sw["P10"].copy()
    sw_raw_stats = sw[["P10", "Proton_density", "Proton_temp"]].describe().T[["count", "mean", "min", "max"]]

    sw = sw.dropna(subset=["time"]).drop_duplicates("time").set_index("time").sort_index()
    sw.index = sw.index.astype("datetime64[ns, UTC]")
    sw = sw.replace(SENTINELS, np.nan)
    empty_cols = sw.columns[sw.isna().all()].tolist()
    sw = sw.drop(columns=empty_cols)

    grid = pd.date_range(sw.index.min(), sw.index.max(), freq="5min", tz="UTC").astype("datetime64[ns, UTC]")
    missing_steps = grid.difference(sw.index)
    sw = sw.reindex(grid)
    sw.index.name = "time"
    nan_pre_interp = int(sw.isna().sum().sum())
    sw_i = sw.interpolate(method="time", limit=3, limit_area="inside")
    nan_post_interp = int(sw_i.isna().sum().sum())

    flux_cols = [c for c in ["P1", "P5", "P10", "P30", "P50", "P100", "E2_0"] if c in sw_i.columns]
    for c in flux_cols:
        sw_i[f"log_{c}"] = np.log10(sw_i[c].clip(lower=1e-2))

    after_stats = sw_i[["P10", "Proton_density", "Proton_temp"]].describe().T[["count", "mean", "min", "max"]]
    summary_ba = pd.DataFrame(
        {
            "before": [
                len(sw_raw),
                int(no_time.sum()),
                int(sentinel_before.sum()),
                len(empty_cols),
                int(len(missing_steps)),
                sw_raw.shape[1],
            ],
            "after": [len(sw_i), 0, 0, 0, 0, sw_i.shape[1]],
        },
        index=[
            "rows",
            "rows without timestamp",
            "sentinel cells",
            "all-missing columns (removed)",
            "missing 5-min steps (interpolated)",
            "columns (after adds log10 cols)",
        ],
    )

    # Integration 1-min -> 5-min
    sat5 = sat[POWER_COLS].resample("5min").mean()
    sat5["sun_frac"] = sat["sunlit"].resample("5min").mean()
    sat5["n_obs"] = sat["sunlit"].resample("5min").count()
    incomplete_bins = int((sat5.n_obs < 5).sum())
    sat5 = sat5[sat5.n_obs == 5].drop(columns="n_obs")
    sat5.index = sat5.index.astype("datetime64[ns, UTC]")
    df5 = sat5.join(sw_i, how="left")

    # Orbit physics
    onsets = sat.index[sat.sunlit.diff() == 1]
    offsets = sat.index[sat.sunlit.diff() == -1]
    orbit_period = pd.Series(onsets).diff().dt.total_seconds().div(60).dropna()
    n_pair = min(len(onsets), len(offsets))
    sun_len = (
        pd.Series(offsets[:n_pair]).values - pd.Series(onsets[:n_pair]).values
    ) / np.timedelta64(1, "m")

    return {
        "sat": sat,
        "sw_i": sw_i,
        "df5": df5,
        "p10_raw": p10_raw,
        "audit_sat": audit_sat,
        "chk": chk,
        "summary_ba": summary_ba,
        "sw_ba_stats": pd.concat({"BEFORE (raw)": sw_raw_stats, "AFTER (clean)": after_stats}, axis=1),
        "empty_cols": empty_cols,
        "missing_steps": list(missing_steps.strftime("%d %H:%M")),
        "nan_pre_interp": nan_pre_interp,
        "nan_post_interp": nan_post_interp,
        "incomplete_bins": incomplete_bins,
        "orbit_period_mean": float(orbit_period.mean()),
        "orbit_period_std": float(orbit_period.std()),
        "sun_len_mean": float(sun_len.mean()),
        "n_orbits": int(len(onsets)),
    }


@st.cache_data(show_spinner="Engineering features & running walk-forward feature selection...")
def run_features_and_models(df5, sat_sunlit, orbit_min, sun_min, n_splits):
    t0 = df5.index[0]
    epoch = fit_epoch(sat_sunlit.to_frame("sunlit"), t0, orbit_min=orbit_min)
    sun5 = df5[df5.sun_frac == 1]
    noise_floor = float(sun5.Total_Solar_Power_W.std())
    mean_sun_p = float(sun5.Total_Solar_Power_W.mean())

    X_all = build_features(df5, t0, epoch, orbit_min=orbit_min, sun_min=sun_min, step=5)
    ORB = [c for c in X_all.columns if c.startswith("orb_") or c == "sun_frac_pred"]
    PWR = [c for c in X_all.columns if c.startswith("p_") or c == "sun_obs_lag1"]
    SWF = [c for c in X_all.columns if any(c.startswith(v + "_lag") for v in SW_VARS) or c == "dSYM_H_1h"]

    data = X_all.join(df5[["Total_Solar_Power_W", "sun_frac", "SYM_H", "AE", "P10"]]).rename(
        columns={"Total_Solar_Power_W": "y"}
    )
    data = data.dropna(subset=ORB + PWR + SWF + ["y"])
    y = data["y"]
    Xf = data[ORB + PWR + SWF]

    n = len(data)
    n_dev = int(0.8 * n)
    dev_idx, test_idx = data.index[:n_dev], data.index[n_dev:]
    Xd, yd = Xf.loc[dev_idx], y.loc[dev_idx]
    Xt, yt = Xf.loc[test_idx], y.loc[test_idx]

    # Relevance
    spear = Xd.apply(lambda c: stats.spearmanr(c, yd)[0]).abs()
    mi = pd.Series(mutual_info_regression(Xd, yd, n_neighbors=5, random_state=SEED), index=Xd.columns)
    corr = Xd.corr().abs()
    rel = pd.DataFrame(
        {
            "group": ["ORB" if c in ORB else "PWR" if c in PWR else "SW" for c in Xd.columns],
            "Spearman": spear,
            "MI": mi,
        }
    ).sort_values("MI", ascending=False)

    kept = []
    for c in rel.index:
        if all(corr.loc[c, k] < 0.95 for k in kept):
            kept.append(c)
    dropped = [c for c in rel.index if c not in kept]

    # Feature-set CV comparison
    SETS = {
        "A  ORB only": ORB,
        "B  ORB+PWR": ORB + PWR,
        "C  ORB+PWR+SW (all)": ORB + PWR + SWF,
        "D  ORB+SW": ORB + SWF,
        "E  ORB+PWR+top-5 SW (MI)": ORB + PWR + list(rel[rel.group == "SW"].index[:5]),
        "F  PWR only (no ephemeris)": PWR,
    }
    rows = []
    for name, cols in SETS.items():
        ts = time.perf_counter()
        rr = cv_scores(make_ridge, Xd, yd, cols, n_splits=n_splits)
        rl = cv_scores(make_lgbm, Xd, yd, cols, n_splits=n_splits)
        rows.append(
            dict(
                set=name,
                n_features=len(cols),
                Ridge_RMSE=rr.mean(),
                LGBM_RMSE=rl.mean(),
                LGBM_SE=rl.std(ddof=1) / np.sqrt(n_splits),
                seconds=time.perf_counter() - ts,
            )
        )
    fs_cmp = pd.DataFrame(rows).set_index("set")
    best_set = fs_cmp.LGBM_RMSE.idxmin()
    thr = fs_cmp.loc[best_set, "LGBM_RMSE"] + fs_cmp.loc[best_set, "LGBM_SE"]
    chosen = fs_cmp[fs_cmp.LGBM_RMSE <= thr].sort_values("n_features").index[0]
    FEATS = SETS[chosen]

    # Permutation importance on last CV fold
    tscv = TimeSeriesSplit(n_splits=n_splits)
    tr, te = list(tscv.split(Xd))[-1]
    m_pi = make_lgbm().fit(Xd[FEATS].iloc[tr], yd.iloc[tr])
    pi = permutation_importance(
        m_pi,
        Xd[FEATS].iloc[te],
        yd.iloc[te],
        n_repeats=10,
        random_state=SEED,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
    )
    pim = pd.Series(pi.importances_mean, index=FEATS).sort_values(ascending=False)

    # Hyperparameter tuning
    def tune(make_fn, grid, cols):
        res = []
        for params in grid:
            r = cv_scores(lambda p=params: make_fn(**p), Xd, yd, cols, n_splits=n_splits)
            res.append(
                dict(
                    **{k: str(v) for k, v in params.items()},
                    cv_rmse=r.mean(),
                    cv_se=r.std(ddof=1) / np.sqrt(n_splits),
                )
            )
        return pd.DataFrame(res)

    grid_ridge = [dict(alpha=a) for a in (0.1, 1, 10, 100)]
    grid_lgb = [dict(num_leaves=nl, n_estimators=ne) for nl in (4, 8, 15) for ne in (150, 300, 600)]
    grid_mlp = [dict(hidden=h, alpha=a) for h in ((16,), (64, 32)) for a in (1e-4, 1e-2)]

    tab_r = tune(make_ridge, grid_ridge, FEATS)
    tab_l = tune(make_lgbm, grid_lgb, FEATS)
    tab_m = tune(make_mlp, grid_mlp, FEATS)

    best_r = grid_ridge[int(tab_r.cv_rmse.idxmin())]
    best_l = grid_lgb[int(tab_l.cv_rmse.idxmin())]
    best_m = grid_mlp[int(tab_m.cv_rmse.idxmin())]

    MODELS = {
        "Ridge": (lambda: make_ridge(**best_r), FEATS),
        "LightGBM": (lambda: make_lgbm(**best_l), FEATS),
        "MLP": (lambda: make_mlp(**best_m), FEATS),
    }
    ALL_FEATS = ORB + PWR + SWF
    ABLATION = {
        "LightGBM (all feats)": (lambda: make_lgbm(**best_l), ALL_FEATS),
        "MLP (all feats)": (lambda: make_mlp(**best_m), ALL_FEATS),
    }

    preds_test, oof_preds, cost = {}, {}, []
    preds_test["Persistence"] = Xt["p_lag1"].clip(lower=0).values
    preds_test["Seasonal-naive 90 min"] = Xt["p_lag18"].clip(lower=0).values

    for name, (mk, cols) in {**MODELS, **ABLATION}.items():
        ts = time.perf_counter()
        m = mk().fit(Xd[cols], yd)
        fit_s = time.perf_counter() - ts
        ts = time.perf_counter()
        p = predict_clip(m, Xt[cols])
        pred_s = time.perf_counter() - ts
        preds_test[name] = p
        if name == "Ridge":
            size = f"{len(cols) + 1} coefficients"
        elif name.startswith("LightGBM"):
            size = f"{m.booster_.num_trees()} trees"
        else:
            est = m.regressor_[-1]
            size = f"{sum(w.size for w in est.coefs_) + sum(b.size for b in est.intercepts_)} weights"
        cost.append(
            dict(
                model=name,
                n_features=len(cols),
                fit_s=fit_s,
                predict_ms_per_1000=pred_s / len(Xt) * 1e6,
                size=size,
            )
        )

    fold_scores = {}
    for name, (mk, cols) in {**MODELS, **ABLATION}.items():
        rm, oof = cv_scores(mk, Xd, yd, cols, n_splits=n_splits, return_oof=True)
        oof_preds[name] = oof
        if name in MODELS:
            fold_scores[name] = rm

    first_oof = oof_preds["Ridge"].first_valid_index()
    oof_idx = oof_preds["Ridge"].loc[first_oof:].index
    oof_preds = {k: v.loc[oof_idx].values for k, v in oof_preds.items()}
    oof_preds["Persistence"] = Xd.loc[oof_idx, "p_lag1"].clip(lower=0).values
    oof_preds["Seasonal-naive 90 min"] = Xd.loc[oof_idx, "p_lag18"].clip(lower=0).values
    yo = yd.loc[oof_idx].values

    return {
        "t0": t0,
        "epoch": epoch,
        "noise_floor": noise_floor,
        "mean_sun_p": mean_sun_p,
        "data": data,
        "ORB": ORB,
        "PWR": PWR,
        "SWF": SWF,
        "rel": rel,
        "kept": kept,
        "dropped": dropped,
        "fs_cmp": fs_cmp,
        "best_set": best_set,
        "chosen": chosen,
        "FEATS": FEATS,
        "pim": pim,
        "tab_r": tab_r,
        "tab_l": tab_l,
        "tab_m": tab_m,
        "best_r": best_r,
        "best_l": best_l,
        "best_m": best_m,
        "dev_idx": dev_idx,
        "test_idx": test_idx,
        "oof_idx": oof_idx,
        "Xt": Xt,
        "yt": yt,
        "yo": yo,
        "preds_test": preds_test,
        "oof_preds": oof_preds,
        "cost": pd.DataFrame(cost).set_index("model"),
        "fold_tab": pd.DataFrame(fold_scores, index=[f"fold {i+1}" for i in range(n_splits)]),
    }


@st.cache_data(show_spinner="Running statistical validation (DM + block bootstrap)...")
def run_stats(preds_test, yt_vals, sf_test, mean_sun_p, n_boot=1000):
    rng_s = np.random.default_rng(SEED)
    practical_w = 0.01 * mean_sun_p
    pairs = [
        ("Ridge", "Seasonal-naive 90 min"),
        ("LightGBM", "Ridge"),
        ("MLP", "Ridge"),
        ("LightGBM", "MLP"),
        ("LightGBM (all feats)", "LightGBM"),
    ]

    def run_family(mask):
        rows = []
        for nameA, nameB in pairs:
            eA = (preds_test[nameA] - yt_vals)[mask]
            eB = (preds_test[nameB] - yt_vals)[mask]
            ix = block_idx(len(eA), rng_s, B=n_boot, L=18)
            d_mae = np.abs(eA)[ix].mean(1) - np.abs(eB)[ix].mean(1)
            d_rmse = np.sqrt((eA[ix] ** 2).mean(1)) - np.sqrt((eB[ix] ** 2).mean(1))
            stat, p_dm = dm_test(eA, eB, bw=18)
            try:
                p_w = stats.wilcoxon(np.abs(eA), np.abs(eB)).pvalue
            except ValueError:
                p_w = 1.0
            rows.append(
                dict(
                    A=nameA,
                    B=nameB,
                    dMAE=np.abs(eA).mean() - np.abs(eB).mean(),
                    dMAE_lo=np.percentile(d_mae, 2.5),
                    dMAE_hi=np.percentile(d_mae, 97.5),
                    dRMSE=np.sqrt((eA**2).mean()) - np.sqrt((eB**2).mean()),
                    DM_stat=stat,
                    p_DM=p_dm,
                    p_Wilcoxon=p_w,
                )
            )
        res = pd.DataFrame(rows)
        res["p_DM_Holm"] = holm(res.p_DM.values)
        res["stat_sig"] = res.p_DM_Holm < 0.05
        res["practical"] = np.where(
            (res.dMAE_lo > practical_w) | (res.dMAE_hi < -practical_w),
            "material",
            np.where(
                (res.dMAE_lo > -practical_w) & (res.dMAE_hi < practical_w),
                f"negligible (within ±{practical_w:.3f} W)",
                "inconclusive",
            ),
        )
        return res

    res_all = run_family(np.ones(len(yt_vals), bool))
    res_sun = run_family(sf_test == 1)

    ci_rows = []
    for k in ["Persistence", "Seasonal-naive 90 min", "Ridge", "LightGBM", "MLP"]:
        e = preds_test[k] - yt_vals
        ix = block_idx(len(e), rng_s, B=n_boot, L=18)
        mae_b = np.abs(e)[ix].mean(1)
        rmse_b = np.sqrt((e[ix] ** 2).mean(1))
        ci_rows.append(
            dict(
                model=k,
                MAE=np.abs(e).mean(),
                MAE_CI=f"[{np.percentile(mae_b, 2.5):.4f}, {np.percentile(mae_b, 97.5):.4f}]",
                RMSE=np.sqrt((e**2).mean()),
                RMSE_CI=f"[{np.percentile(rmse_b, 2.5):.4f}, {np.percentile(rmse_b, 97.5):.4f}]",
            )
        )
    return res_all, res_sun, pd.DataFrame(ci_rows).set_index("model"), practical_w


@st.cache_data(show_spinner="Running Bonus space-weather impact analysis...")
def run_bonus(sat, sw_i, df5, eq_pct=1.0, n_perm_orb=600, n_perm_5m=200):
    rng_b = np.random.default_rng(SEED)
    sat1 = sat.copy()
    sat1["orbit"] = (sat1["sunlit"].diff() == 1).cumsum()
    sw_cols = ["SYM_H", "AE", "SW_speed", "SW_density", "Bz", "P10", "log_P10", "log_E2_0"]
    sw_cols = [c for c in sw_cols if c in sw_i.columns]
    m1 = pd.merge_asof(
        sat1.reset_index().rename(columns={"timestamp": "t"}),
        sw_i[sw_cols].reset_index().rename(columns={"time": "t"}),
        on="t",
        direction="backward",
        tolerance=pd.Timedelta("10min"),
    ).set_index("t")
    obs_cols = [
        "Total_Solar_Power_W",
        "Panel1_Power_W",
        "Panel2_Power_W",
        "Panel1_Voltage_V",
        "Panel1_Current_A",
        "Panel2_Voltage_V",
        "Panel2_Current_A",
    ]
    sun1 = m1[(m1.sunlit == 1) & (m1.orbit > 0)]
    g = sun1.groupby("orbit")
    orb = g[obs_cols].mean()
    orb["t_on"] = g.apply(lambda d: d.index.min())
    orb["n_sun"] = g.size()
    orb = orb[orb.n_sun >= 44]

    def sw_desc(t0):
        w = sw_i.loc[t0 : t0 + pd.Timedelta(minutes=89)]
        return pd.Series(
            dict(
                SYM_H_min=w.SYM_H.min(),
                AE_max=w.AE.max(),
                SW_speed=w.SW_speed.mean(),
                Bz_min=w.Bz.min(),
                P10_max=w.P10.max(),
                log_E2_0=w.log_E2_0.mean() if "log_E2_0" in w.columns else np.nan,
            )
        )

    D = pd.DataFrame([sw_desc(t) for t in orb.t_on], index=orb.index)
    orb = orb.join(D)
    orb["log10_P10max"] = np.log10(orb.P10_max.clip(lower=1e-2))

    quiet = (orb.SYM_H_min > -50) & (orb.AE_max < 500) & (orb.P10_max < 10)
    conds = {
        "Intense storm (SYM-H min ≤ -100 nT)": orb.SYM_H_min <= -100,
        "Extreme storm (SYM-H min ≤ -250 nT)": orb.SYM_H_min <= -250,
        "Strong substorm (AE max ≥ 1000 nT)": orb.AE_max >= 1000,
        "Fast solar wind (mean ≥ 600 km/s)": orb.SW_speed >= 600,
        "Proton event (P10 max ≥ 10 pfu)": orb.P10_max >= 10,
    }

    rows = []
    for cname, mask in conds.items():
        if mask.sum() < 5:
            continue
        ev = mask & ~quiet
        for col in obs_cols:
            a = orb.loc[ev, col].to_numpy()
            b = orb.loc[quiet, col].to_numpy()
            d_pct = (a.mean() - b.mean()) / b.mean() * 100
            A = a[rng_b.integers(0, len(a), (2000, len(a)))].mean(1)
            Bm = b[rng_b.integers(0, len(b), (2000, len(b)))].mean(1)
            bs = (A - Bm) / Bm * 100
            U, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            lo, hi = np.percentile(bs, [2.5, 97.5])
            lo90, hi90 = np.percentile(bs, [5, 95])
            rows.append(
                dict(
                    condition=cname,
                    metric=col,
                    n_event=len(a),
                    diff_pct=d_pct,
                    ci_lo=lo,
                    ci_hi=hi,
                    cliffs_delta=2 * U / (len(a) * len(b)) - 1,
                    p_MWU=p,
                    equivalent=bool(lo90 > -eq_pct and hi90 < eq_pct),
                )
            )
    eff = pd.DataFrame(rows)
    eff["p_Holm"] = holm(eff.p_MWU.values)
    eff["sig"] = eff.p_Holm < 0.05
    main = eff[eff.condition == list(conds)[0]].set_index("metric")

    # Dose response
    cls = pd.cut(
        orb.SYM_H_min,
        [-1000, -250, -100, -50, 1000],
        labels=["extreme ≤-250", "intense -250..-100", "moderate -100..-50", "quiet/weak >-50"],
    )
    dose_tab = orb.groupby(cls, observed=True)[["Total_Solar_Power_W", "Panel1_Power_W", "Panel2_Power_W"]].agg(
        ["count", "mean", "std"]
    )
    groups = [orb.loc[cls == c, "Total_Solar_Power_W"].values for c in cls.cat.categories if (cls == c).sum() > 2]
    kw_h, kw_p = stats.kruskal(*groups)
    rho_sym, p_sym = stats.spearmanr(orb.SYM_H_min, orb.Total_Solar_Power_W)

    # Orbit-level lag correlations
    dv_cols = ["SYM_H_min", "AE_max", "SW_speed", "Bz_min", "log10_P10max", "log_E2_0"]
    DV = {c: orb[c].interpolate().bfill().ffill().to_numpy() for c in dv_cols}
    ry = rankdata(orb.Total_Solar_Power_W.to_numpy())
    rD = {c: rankdata(v) for c, v in DV.items()}
    lags_o = list(range(0, 17))
    obs_o = np.array([[fast_corr(ry[k:], rD[c][: len(rD[c]) - k]) for k in lags_o] for c in rD])
    n_o = len(ry)
    null_o = np.empty((n_perm_orb, *obs_o.shape))
    for i in range(n_perm_orb):
        s = int(rng_b.integers(10, n_o - 10))
        null_o[i] = [[fast_corr(ry[k:], np.roll(rD[c], s)[: n_o - k]) for k in lags_o] for c in rD]
    p_marg = (1 + (np.abs(null_o) >= np.abs(obs_o)).sum(0)) / (1 + n_perm_orb)
    max_null = np.abs(null_o).max(axis=(1, 2))
    thr_o = float(np.percentile(max_null, 95))
    p_fw_o = float((1 + (max_null >= np.abs(obs_o).max()).sum()) / (1 + n_perm_orb))

    pi_, pj_ = np.unravel_index(np.abs(obs_o).argmax(), obs_o.shape)
    pname, plag = list(rD)[pi_], lags_o[pj_]
    pa = orb.Total_Solar_Power_W.to_numpy()[plag:]
    pb = DV[pname][: len(DV[pname]) - plag]
    lr = stats.linregress(pb, pa)
    peak_pct = abs(lr.slope) * pb.std() / orb.Total_Solar_Power_W.mean() * 100

    # 5-min level lag correlations
    yy = df5["Total_Solar_Power_W"].where(df5.sun_frac == 1).to_numpy()
    SW5 = {c: df5[c].to_numpy() for c in ["SYM_H", "AE", "SW_speed", "log_P10"] if c in df5.columns}
    lags5 = list(range(0, 73))

    def corr5(y_arr, s_arr):
        out = []
        for k in lags5:
            a = y_arr[k:]
            b = s_arr[: len(s_arr) - k]
            m = ~np.isnan(a) & ~np.isnan(b)
            out.append(fast_corr(a[m], b[m]) if m.sum() > 50 else np.nan)
        return np.array(out)

    obs5 = np.array([corr5(yy, SW5[c]) for c in SW5])
    n5 = len(yy)
    null5 = np.empty((n_perm_5m, *obs5.shape))
    for i in range(n_perm_5m):
        s = int(rng_b.integers(288, n5 - 288))
        null5[i] = [corr5(yy, np.roll(SW5[c], s)) for c in SW5]
    maxnull5 = np.nanmax(np.abs(null5), axis=(1, 2))
    thr5 = float(np.percentile(maxnull5, 95))
    p_fw5 = float((1 + (maxnull5 >= np.nanmax(np.abs(obs5))).sum()) / (1 + n_perm_5m))

    # Verdict
    sig_any = bool(main["sig"].any())
    eq_all = bool(main["equivalent"].all())
    perm_sig = (p_fw_o < 0.05) or (p_fw5 < 0.05)
    if not sig_any and not perm_sig and eq_all:
        verdict = f"NO statistically or practically meaningful relationship (effects indistinguishable from 0 AND demonstrably smaller than ±{eq_pct:g}%)."
    elif not sig_any and perm_sig and peak_pct < eq_pct and eq_all:
        verdict = (
            f"WEAK / LIMITED relationship: event-vs-quiet contrasts show nothing (all {len(main)} quantities equivalent within ±{eq_pct:g}%), "
            f"but the orbit-level lag scan finds one isolated weak association ({pname}, {plag * 1.5:g} h lag, ρ={obs_o[pi_, pj_]:.2f}) "
            f"worth ≈{peak_pct:.2f}% of power — statistically detectable, practically negligible, and not seen at 5-min resolution."
        )
    elif not sig_any and not perm_sig:
        verdict = "NO statistically significant relationship; equivalence not established for every quantity."
    else:
        verdict = "EVIDENCE of a relationship — see tables for magnitude."

    return {
        "orb": orb,
        "eff": eff,
        "main": main,
        "quiet_n": int(quiet.sum()),
        "dose_tab": dose_tab,
        "kw_h": float(kw_h),
        "kw_p": float(kw_p),
        "rho_sym": float(rho_sym),
        "p_sym": float(p_sym),
        "obs_o": obs_o,
        "p_marg": p_marg,
        "thr_o": thr_o,
        "p_fw_o": p_fw_o,
        "dv_names": list(rD),
        "lags_o": lags_o,
        "obs5": obs5,
        "thr5": thr5,
        "p_fw5": p_fw5,
        "sw5_names": list(SW5),
        "lags5": lags5,
        "verdict": verdict,
        "panel_corr": float(orb[["Panel1_Power_W", "Panel2_Power_W"]].corr().iloc[0, 1]),
    }


# ---------------------------------------------------------------------------
# Sidebar UI
# ---------------------------------------------------------------------------
st.sidebar.title("🛰️ Controls & Data")
st.sidebar.caption("Upload the two dataset files or place them in the app folder.")

default_sat = Path("RAW_Satellite_Power_Panel1_Panel2_May2024.csv")
default_sw = Path("All_spaceweather_5M.xlsx")

sat_file = st.sidebar.file_uploader("Satellite telemetry CSV", type=["csv"])
sw_file = st.sidebar.file_uploader("Space weather Excel (.xlsx)", type=["xlsx"])
sw_sheet = st.sidebar.text_input("Excel sheet name", value="goess_part_flux_P5M")

st.sidebar.divider()
st.sidebar.subheader("Pipeline Settings")
sun_thresh = st.sidebar.slider("Sunlit power threshold (W)", 0.1, 2.0, 0.5, 0.1)
orbit_min = st.sidebar.number_input("Nominal orbit period (min)", value=90.0, step=1.0)
n_splits = st.sidebar.slider("Walk-forward CV folds", 3, 8, 5)
n_boot = st.sidebar.selectbox("Block bootstrap resamples", [500, 1000, 2000, 4000], index=1)
eq_pct = st.sidebar.slider("TOST equivalence margin (%)", 0.5, 3.0, 1.0, 0.5)

sat_bytes = sat_file.getvalue() if sat_file else (default_sat.read_bytes() if default_sat.exists() else None)
sw_bytes = sw_file.getvalue() if sw_file else (default_sw.read_bytes() if default_sw.exists() else None)

# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------
st.title("Space Weather & Satellite Solar Array Telemetry Analytics")
st.caption("Interactive Streamlit dashboard for the full reproducible pipeline — data audit, feature selection, forecasting, statistical validation, and geomagnetic-storm impact analysis.")

if sat_bytes is None or sw_bytes is None:
    st.info(
        "Please upload both **`RAW_Satellite_Power_Panel1_Panel2_May2024.csv`** and **`All_spaceweather_5M.xlsx`** "
        "in the sidebar (or place them in the same directory as `app.py`) to run the analytics pipeline."
    )
    st.stop()

# Run Pipeline
prep = load_and_clean(sat_bytes, sw_bytes, sw_sheet, sun_thresh=sun_thresh)
res = run_features_and_models(
    prep["df5"], prep["sat"]["sunlit"], orbit_min=orbit_min, sun_min=float(round(prep["sun_len_mean"])), n_splits=n_splits
)

tabs = st.tabs(
    [
        "📊 Overview & Data Prep",
        "⚙️ Features & Selection",
        "🤖 Models & Evaluation",
        "📐 Statistical Validation",
        "☀️ Bonus: Space Weather",
        "📝 Decision Log & Conclusions",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: Overview & Data Prep
# ---------------------------------------------------------------------------
with tabs[0]:
    sat = prep["sat"]
    sw_i = prep["sw_i"]
    df5 = prep["df5"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Satellite 1-min rows", f"{len(sat):,}")
    c2.metric("Integrated 5-min bins", f"{len(df5):,}")
    c3.metric("Orbit period (min)", f"{prep['orbit_period_mean']:.2f} ± {prep['orbit_period_std']:.2f}")
    c4.metric("Sunlit fraction", f"{sat.sunlit.mean():.3f}")
    c5.metric("Observed orbits", f"{prep['n_orbits']}")

    st.subheader("Bimodal Power & Voltage Distributions (Eclipse vs Sunlit)")
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
    ax[0].hist(sat.Total_Solar_Power_W, bins=80, color="#2a6fbb")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("Total_Solar_Power_W")
    ax[0].set_title("Eclipse (≈0 W) vs Sunlit (≈4.4 W)")
    ax[1].hist(sat.v_in_0, bins=80, color="#c9722b")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("v_in_0 [mV]")
    ax[1].set_title("Panel-1 Voltage: ≈50 mV vs ≈8 V")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Space-Weather Cleaning: Before vs After")
    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        st.dataframe(prep["summary_ba"], use_container_width=True)
    with col_b:
        st.dataframe(prep["sw_ba_stats"].round(2), use_container_width=True)

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.3))
    ax[0].hist(prep["p10_raw"].dropna(), bins=60, color="#b03a2e")
    ax[0].set_yscale("log")
    ax[0].set_title("BEFORE: raw P10 (sentinel spike)")
    ax[0].set_xlabel("P10 flux")
    ax[1].hist(sw_i["log_P10"].dropna(), bins=60, color="#1e8449")
    ax[1].set_title("AFTER: log10(P10), sentinels removed")
    ax[1].set_xlabel("log10 P10")
    ax[2].plot(sw_i.index, sw_i["log_P10"], lw=0.6, color="#1e8449")
    ax[2].set_title("AFTER: P10 time series")
    ax[2].tick_params(axis="x", rotation=25)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Exploratory Overview")
    fig, ax = plt.subplots(3, 1, figsize=(12, 7.2))
    w = df5.loc[df5.index[0] : df5.index[0] + pd.Timedelta("12h")]
    ax[0].plot(w.index, w.Panel1_Power_W, label="Panel 1")
    ax[0].plot(w.index, w.Panel2_Power_W, label="Panel 2")
    ax[0].plot(w.index, w.Total_Solar_Power_W, "k", label="Total")
    ax[0].legend(ncol=3)
    ax[0].set_title("First 12 h of 5-min telemetry (90-min orbit)")
    ax[0].set_ylabel("W")
    ax[1].plot(df5.index, df5.SYM_H, color="#6c3483", lw=0.7)
    ax[1].axhline(-100, color="r", ls="--", lw=0.8)
    ax[1].set_ylabel("SYM-H [nT]")
    ax[1].set_title("Geomagnetic activity (SYM-H < -100 nT = intense storm)")
    daily = df5[df5.sun_frac == 1].Total_Solar_Power_W.resample("D").mean()
    ax[2].bar(daily.index + pd.Timedelta("12h"), daily.values, width=0.8, color="#2a6fbb")
    ax[2].set_ylim(0, 5.2)
    ax[2].set_ylabel("W")
    ax[2].set_title("Mean sunlit power per day")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("Detailed Satellite Audit & Physical Consistency Checks"):
        c1, c2 = st.columns(2)
        c1.dataframe(prep["audit_sat"].astype(str).to_frame("value"), use_container_width=True)
        c2.dataframe(prep["chk"].to_frame("max abs diff"), use_container_width=True)
        st.caption(
            f"Removed all-missing SW columns: {prep['empty_cols']} | "
            f"Missing 5-min steps interpolated: {prep['missing_steps']} | "
            f"NaN pre/post interp: {prep['nan_pre_interp']} → {prep['nan_post_interp']} | "
            f"Incomplete 5-min satellite bins dropped: {prep['incomplete_bins']}"
        )

# ---------------------------------------------------------------------------
# TAB 2: Features & Selection
# ---------------------------------------------------------------------------
with tabs[1]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Engineered features", f"{len(res['ORB']) + len(res['PWR']) + len(res['SWF'])}")
    c2.metric("Groups (ORB / PWR / SW)", f"{len(res['ORB'])} / {len(res['PWR'])} / {len(res['SWF'])}")
    c3.metric("Selected feature set", res["chosen"])
    c4.metric("Orbit epoch (min)", f"{res['epoch']:.2f}")

    st.subheader("Mutual Information with Target (Development Set)")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    top = res["rel"].head(20)[::-1]
    colors = top.group.map({"ORB": "#2a6fbb", "PWR": "#1e8449", "SW": "#b03a2e"})
    ax[0].barh(top.index, top.MI, color=colors)
    ax[0].set_title("Top 20 features (blue=ORB, green=PWR, red=SW)")
    sw_mi = res["rel"][res["rel"].group == "SW"].MI
    ax[1].bar(range(len(sw_mi)), sw_mi.values, color="#b03a2e")
    ax[1].set_title("MI of all space-weather features (≈0)")
    ax[1].set_xlabel("SW feature rank")
    ax[1].set_ylabel("MI [nats]")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Walk-Forward CV Feature-Set Comparison (One-SE Rule)")
    st.dataframe(res["fs_cmp"].round(4), use_container_width=True)
    st.success(
        f"Best CV set: **{res['best_set']}** | One-SE rule selects: **{res['chosen']}** ({len(res['FEATS'])} features: `{', '.join(res['FEATS'])}`)"
    )

    col1, col2 = st.columns([1.2, 1])
    with col1:
        st.subheader("Permutation Importance (Last Walk-Forward Fold)")
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        res["pim"].head(12)[::-1].plot.barh(ax=ax, color="#2a6fbb")
        ax[0] if False else ax.set_title("Increase in RMSE when feature is permuted [W]")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with col2:
        st.subheader("Redundancy Pruning (|r| ≥ 0.95)")
        st.write(f"Kept **{len(res['kept'])}** / **{len(res['rel'])}** features.")
        st.write("Dropped:", ", ".join(res["dropped"]) if res["dropped"] else "None")
        with st.expander("Top 15 Feature Relevance Table"):
            st.dataframe(res["rel"].head(15).round(4), use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 3: Models & Evaluation
# ---------------------------------------------------------------------------
with tabs[2]:
    order = ["Persistence", "Seasonal-naive 90 min", "Ridge", "LightGBM", "MLP", "LightGBM (all feats)", "MLP (all feats)"]
    sf_test = res["data"].loc[res["test_idx"], "sun_frac"].values
    sf_oof = res["data"].loc[res["oof_idx"], "sun_frac"].values

    tab_test = pd.DataFrame({k: metrics(res["yt"].values, res["preds_test"][k], sf_test) for k in order}).T
    tab_oof = pd.DataFrame({k: metrics(res["yo"], res["oof_preds"][k], sf_oof) for k in order}).T

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Noise floor (RMSE_sun)", f"{res['noise_floor']:.3f} W")
    c2.metric("Ridge Test MAE", f"{tab_test.loc['Ridge', 'MAE']:.4f} W")
    c3.metric("LightGBM Test MAE", f"{tab_test.loc['LightGBM', 'MAE']:.4f} W")
    c4.metric("MLP Test MAE", f"{tab_test.loc['MLP', 'MAE']:.4f} W")

    st.subheader(f"Test Set Performance ({len(res['yt'])} bins, untouched last 20%)")
    st.dataframe(tab_test.round(4), use_container_width=True)

    st.subheader(f"Walk-Forward Out-of-Fold on Dev ({len(res['yo'])} bins, includes 10–12 May storm)")
    st.dataframe(tab_oof.round(4), use_container_width=True)

    st.subheader("6-Hour Forecast Comparison & Residuals (Test Set)")
    fig, ax = plt.subplots(2, 1, figsize=(12, 6.2))
    test_idx = res["test_idx"]
    w = slice(test_idx[0] + pd.Timedelta("1D"), test_idx[0] + pd.Timedelta("1D 6h"))
    tw = res["yt"].loc[w]
    ax[0].plot(tw.index, tw.values, "k", lw=2, label="measured")
    for k in ["Persistence", "Seasonal-naive 90 min", "Ridge", "LightGBM", "MLP"]:
        ax[0].plot(tw.index, pd.Series(res["preds_test"][k], index=test_idx).loc[w], lw=1.1, color=COL[k], label=k, alpha=0.9)
    ax[0].set_ylabel("Total power [W]")
    ax[0].legend(ncol=6, fontsize=8, loc="upper center")
    ax[0].set_ylim(-0.2, 5.6)
    ax[0].set_title("Test window slice (4 orbits)")
    for k in ["Ridge", "LightGBM", "MLP"]:
        r = pd.Series(res["preds_test"][k] - res["yt"].values, index=test_idx).loc[w]
        ax[1].plot(r.index, r.values, lw=1, color=COL[k], label=k)
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set_ylabel("error [W]")
    ax[1].legend(ncol=3, fontsize=8)
    ax[1].set_title("Errors concentrate at eclipse entry/exit bins")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Residual Diagnostics")
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    s_mask = sf_test == 1
    for k in ["Seasonal-naive 90 min", "Ridge", "LightGBM", "MLP"]:
        e = (res["preds_test"][k] - res["yt"].values)[s_mask]
        ax[0].hist(e, bins=40, alpha=0.5, label=f"{k} (σ={e.std():.3f})", color=COL[k], density=True)
    ax[0].set_title("Sunlit residuals")
    ax[0].set_xlabel("error [W]")
    ax[0].legend(fontsize=7)

    phase_bin = (np.floor(res["Xt"]["orb_phase_min"].values / 5) * 5).astype(int)
    for k in ["Seasonal-naive 90 min", "Ridge", "LightGBM", "MLP"]:
        ae = pd.Series(np.abs(res["preds_test"][k] - res["yt"].values)).groupby(phase_bin).mean()
        ax[1].plot(ae.index, ae.values, marker="o", ms=3, color=COL[k], label=k)
    ax[1].axvline(round(prep["sun_len_mean"]), color="k", ls=":")
    ax[1].set_title("MAE by orbit phase")
    ax[1].set_xlabel("phase [min]")
    ax[1].set_ylabel("MAE [W]")
    ax[1].legend(fontsize=7)

    r_l = (res["preds_test"]["LightGBM"] - res["yt"].values)[s_mask]
    ax[2].stem(range(1, 25), compute_acf(r_l, nlags=24), basefmt=" ")
    ax[2].set_title("ACF of LightGBM sunlit residuals")
    ax[2].set_xlabel("lag [bins]")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Error by Geomagnetic Condition (OOF, Sunlit)")
        symh_oof = res["data"].loc[res["oof_idx"], "SYM_H"].values
        geo = np.where(symh_oof > -30, "quiet", np.where(symh_oof > -100, "moderate", "intense"))
        fig, ax = plt.subplots(figsize=(6.5, 3.3))
        mask = sf_oof == 1
        for i, k in enumerate(["Ridge", "LightGBM", "MLP"]):
            vals = [np.abs(res["oof_preds"][k] - res["yo"])[mask & (geo == g)].mean() for g in ("quiet", "moderate", "intense")]
            ax.bar(np.arange(3) + i * 0.25, vals, 0.25, label=k, color=COL[k])
        ax.set_xticks(np.arange(3) + 0.25)
        ax.set_xticklabels([f"{g}\n(n={int((mask & (geo == g)).sum())})" for g in ("quiet", "moderate", "intense")])
        ax.set_ylabel("MAE, sunlit [W]")
        ax.legend(fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.subheader("Operational Cost & Model Size")
        st.dataframe(res["cost"].round(3), use_container_width=True)
        with st.expander("Selected Hyperparameters & Worst OOF Days (MLP all feats)"):
            st.write(f"**Ridge:** `{res['best_r']}` | **LightGBM:** `{res['best_l']}` | **MLP:** `{res['best_m']}`")
            oo = pd.DataFrame(
                {"abs_sq_err": (res["oof_preds"]["MLP (all feats)"] - res["yo"]) ** 2, "SYM_H": symh_oof},
                index=res["oof_idx"],
            )
            daily_bad = (
                oo.groupby(oo.index.date)
                .agg(RMSE=("abs_sq_err", lambda v: float(np.sqrt(v.mean()))), SYM_H_min=("SYM_H", "min"))
                .sort_values("RMSE", ascending=False)
            )
            st.dataframe(daily_bad.head(5).round(3), use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 4: Statistical Validation
# ---------------------------------------------------------------------------
with tabs[3]:
    sf_test = res["data"].loc[res["test_idx"], "sun_frac"].values
    res_all, res_sun, ci_tab, practical_w = run_stats(
        res["preds_test"], res["yt"].values, sf_test, res["mean_sun_p"], n_boot=n_boot
    )
    st.info(
        f"Practical-significance threshold: **±{practical_w:.4f} W** (1% of mean sunlit power). "
        f"Primary test: **Diebold–Mariano with Newey–West HAC variance (bw=18)** + Holm correction. "
        f"CIs via **circular block bootstrap** ({n_boot} resamples, block=18 bins)."
    )

    st.subheader("Pairwise Comparisons — ALL Test Bins (negative Δ ⇒ A better than B)")
    st.dataframe(res_all.set_index(["A", "B"]).round(4), use_container_width=True)

    st.subheader("Pairwise Comparisons — FULLY-SUNLIT Test Bins Only")
    st.dataframe(res_sun.set_index(["A", "B"]).round(4), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Block-Bootstrap 95% CIs (Test Metrics)")
        st.dataframe(ci_tab, use_container_width=True)
    with col2:
        st.subheader("Walk-Forward CV RMSE per Fold")
        st.dataframe(res["fold_tab"].round(4), use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 5: Bonus Space Weather
# ---------------------------------------------------------------------------
with tabs[4]:
    bonus = run_bonus(prep["sat"], prep["sw_i"], prep["df5"], eq_pct=eq_pct)
    st.markdown(f'<div class="verdict-box"><b>Automated verdict from the evidence:</b> {bonus["verdict"]}</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Complete orbits", f"{len(bonus['orb'])}")
    c2.metric("Quiet reference orbits", f"{bonus['quiet_n']}")
    c3.metric("Kruskal–Wallis p (dose)", f"{bonus['kw_p']:.3f}")
    c4.metric("Panel 1 vs Panel 2 corr", f"{bonus['panel_corr']:.3f}")

    st.subheader("Intense-Storm Orbits (SYM-H min ≤ -100 nT) vs Quiet Orbits")
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.0))
    main = bonus["main"]
    y_pos = np.arange(len(main))
    ax[0].axvspan(-eq_pct, eq_pct, color="#d5f5e3", label=f"±{eq_pct:g}% equivalence zone")
    ax[0].errorbar(
        main.diff_pct,
        y_pos,
        xerr=[main.diff_pct - main.ci_lo, main.ci_hi - main.diff_pct],
        fmt="o",
        color="#b03a2e",
        capsize=3,
    )
    ax[0].set_yticks(y_pos)
    ax[0].set_yticklabels(main.index)
    ax[0].axvline(0, color="k", lw=0.6)
    ax[0].legend(loc="lower right", fontsize=8)
    ax[0].set_xlabel("diff vs quiet orbits [%] (95% bootstrap CI)")
    ax[0].set_title("Intense storm: P, V, I of both panels")

    orb = bonus["orb"]
    ax[1].plot(orb.t_on, orb.SYM_H_min, color="#6c3483", lw=0.8)
    ax[1].set_ylabel("orbit-min SYM-H [nT]", color="#6c3483")
    ax2 = ax[1].twinx()
    ax2.plot(orb.t_on, orb.Total_Solar_Power_W, color="#2a6fbb", lw=0.7)
    ax2.set_ylim(4.2, 4.65)
    ax2.set_ylabel("orbit-mean sunlit power [W]", color="#2a6fbb")
    ax2.grid(False)
    ax[1].set_title("Storm (purple) vs sunlit power (blue)")
    ax[1].tick_params(axis="x", rotation=25)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(main.drop(columns=["condition"]).round(4), use_container_width=True)

    st.subheader("Delayed Relationships (Circular-Shift Permutation Null)")
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        im = ax.imshow(bonus["obs_o"], aspect="auto", cmap="RdBu_r", vmin=-0.3, vmax=0.3)
        ax.set_yticks(range(len(bonus["dv_names"])))
        ax.set_yticklabels(bonus["dv_names"])
        ax.set_xticks(range(0, len(bonus["lags_o"]), 2))
        ax.set_xticklabels([f"{k * 1.5:g}" for k in bonus["lags_o"][::2]])
        ax.set_xlabel("lag [hours]")
        ax.set_title(f"Orbit-level Spearman ρ (FW p={bonus['p_fw_o']:.3f}, thr={bonus['thr_o']:.3f})")
        ax.grid(False)
        for i, j in zip(*np.where(bonus["p_marg"] < 0.05)):
            ax.plot(j, i, "k*", ms=4)
        plt.colorbar(im, label="ρ")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        for i, c in enumerate(bonus["sw5_names"]):
            ax.plot(np.array(bonus["lags5"]) * 5 / 60, bonus["obs5"][i], label=c, lw=1.2)
        ax.axhspan(-bonus["thr5"], bonus["thr5"], color="grey", alpha=0.25, label="95% FW null band")
        ax.set_xlabel("lag [h]")
        ax.set_ylabel("r")
        ax.set_title(f"5-min sunlit cross-corr (FW p={bonus['p_fw5']:.3f})")
        ax.legend(ncol=3, fontsize=7)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with st.expander("Dose–Response by Storm Intensity Class & All 35 Event Contrasts"):
        st.dataframe(bonus["dose_tab"].round(4), use_container_width=True)
        st.write(f"Spearman(SYM-H min, orbit-mean power) = **{bonus['rho_sym']:.3f}** (p={bonus['p_sym']:.3f})")
        st.dataframe(bonus["eff"].round(4), use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 6: Decision Log & Conclusions
# ---------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Technical Decision Log")
    dl = build_decision_log(res["chosen"])
    dl.index = np.arange(1, len(dl) + 1)
    dl.index.name = "#"
    st.dataframe(dl, use_container_width=True)
    st.download_button(
        "Download decision_log.csv",
        data=dl.to_csv().encode("utf-8"),
        file_name="decision_log.csv",
        mime="text/csv",
    )

    st.subheader("Key Conclusions")
    st.markdown(
        """
- **Data quality:** The satellite telemetry is clean (no NaN, duplicates, or gaps; exact 90-min orbit, ~45 min sunlight). The space-weather sheet contained sentinel missing codes (`-100000`, `-999.9`, `-1000`), two empty electron channels (`E_8`, `E4_0`), timestamp-less tail rows, and 3 missing 5-min steps.
- **Forecasting (5 min ahead):** Orbit geometry explains almost all variance. Ridge regression on the 8 orbit features achieves accuracy statistically and practically indistinguishable from LightGBM and MLP while using only 9 parameters.
- **Robustness warning:** The all-feature MLP extrapolates poorly during the 10–11 May geomagnetic super-storm (out-of-fold RMSE spikes), reinforcing the value of the compact orbit-based feature set.
- **Bonus — Space weather vs. solar array:** No practically meaningful degradation is detected; event-vs-quiet contrasts for power, voltage, and current of both panels lie well within the ±1% equivalence zone.
- **Limitations:** Single month, single orbit, single satellite, very regular telemetry, quiet final test window, and no panel temperature or attitude measurements.
        """
    )