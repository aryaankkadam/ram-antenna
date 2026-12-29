#!/usr/bin/env python3
"""
Train Ram Antenna ML models STRICTLY on real full-wave EM simulation datasets.
Zero synthetic / formula-generated training rows.

Datasets:
  1. data/cst_kientvepu.csv
     - 1,041 real CST Microwave Studio inset-fed rectangular patch simulations
     - Source: KientvEPU/Design-Patch-Antena-with-Machine-Learning
               (Scientific Reports 2026, doi:10.1038/s41598-026-35564-9)
     - Substrate: FR-4 (er = 4.4, h = 1.6 mm), f0 in [0.607, 6.500] GHz, all S11 < -20 dB
  2. data/hf_becklabash.parquet
     - 2,051 real openEMS FDTD coaxial-fed rectangular patch simulations (1,000-pt S11 curves)
     - Source: becklabash/rectangular-patch-antenna-freq-response
               (LaBash et al., arXiv:2505.18188, MIT License)
     - Substrate: OSH Park 4-layer (er = 3.68, h = 1.61 mm), f in [1, 10] GHz

Outputs:
  src/lib/trainedWeights.json (compact float arrays for in-browser TypeScript inference)
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
CST_PATH = ROOT / "data" / "cst_kientvepu.csv"
HF_PATH = ROOT / "data" / "hf_becklabash.parquet"
OUT_PATH = ROOT / "src" / "lib" / "trainedWeights.json"

C0 = 2.99792458e8
SEED = 42


def balanis_f0(w: np.ndarray, l: np.ndarray, h: np.ndarray | float, er: np.ndarray | float) -> np.ndarray:
    e_eff = (er + 1.0) / 2.0 + ((er - 1.0) / 2.0) * np.power(1.0 + 12.0 * np.maximum(0.001, h / np.maximum(0.05, w)), -0.5)
    wh = np.maximum(0.1, w / np.maximum(0.05, h))
    dl = 0.412 * h * ((e_eff + 0.3) * (wh + 0.264)) / np.maximum(0.05, (e_eff - 0.258) * (wh + 0.8))
    return C0 / (2.0 * ((l + 2.0 * dl) / 1000.0) * np.sqrt(e_eff)) / 1e9


def round_nested(obj, digits: int = 5):
    if isinstance(obj, np.ndarray):
        return round_nested(obj.tolist(), digits)
    if isinstance(obj, (list, tuple)):
        return [round_nested(x, digits) for x in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), digits)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def export_mlp(mlp: MLPRegressor, x_scaler: StandardScaler, y_scaler: StandardScaler | None, activation: str, metrics: dict) -> dict:
    sizes = [int(x_scaler.mean_.shape[0])] + [int(s) for s in mlp.hidden_layer_sizes] + [int(mlp.coefs_[-1].shape[1])]
    # Flatten weights as [out * in + in_idx] to match TypeScript forwardMLP
    weights = [w.T.reshape(-1) for w in mlp.coefs_]
    biases = [b for b in mlp.intercepts_]
    y_mean = y_scaler.mean_ if y_scaler is not None else np.zeros(sizes[-1])
    y_std = y_scaler.scale_ if y_scaler is not None else np.ones(sizes[-1])
    return {
        "activation": activation,
        "layerSizes": sizes,
        "xMean": round_nested(x_scaler.mean_, 6),
        "xStd": round_nested(x_scaler.scale_, 6),
        "yMean": round_nested(y_mean, 6),
        "yStd": round_nested(y_std, 6),
        "weights": round_nested(weights, 5),
        "biases": round_nested(biases, 5),
        "metrics": metrics,
    }


def extract_openems_tm10(hf: pd.DataFrame) -> pd.DataFrame:
    freqs = np.array(hf["frequencies"].iloc[0], dtype=np.float64) / 1e9
    s11_mat = np.vstack(hf["s11"].values).astype(np.float64)
    w_arr = hf["width"].values.astype(np.float64)
    l_arr = hf["length"].values.astype(np.float64)
    p_arr = hf["feed_y"].values.astype(np.float64)
    fb_arr = balanis_f0(w_arr, l_arr, 1.61, 3.68)

    rows = []
    for i in range(len(hf)):
        s = s11_mat[i]
        fb = fb_arr[i]
        # Global min for reference / spectrum reporting
        g_idx = int(np.argmin(s))
        g_f0 = float(freqs[g_idx])
        g_s11 = float(s[g_idx])

        # Fundamental TM10 mode dip search within ±28% of analytical cavity resonance
        dips = [
            j
            for j in range(1, len(s) - 1)
            if s[j] < s[j - 1] and s[j] < s[j + 1] and s[j] < -5.0 and 0.72 * fb <= freqs[j] <= 1.28 * fb
        ]
        if not dips:
            continue
        best = min(dips, key=lambda j: s[j])
        f0 = float(freqs[best])
        s_min = float(s[best])
        bw = np.nan
        f_low = np.nan
        f_high = np.nan
        if s_min < -10.0:
            lo = best
            while lo > 0 and s[lo - 1] <= -10.0:
                lo -= 1
            hi = best
            while hi < len(freqs) - 1 and s[hi + 1] <= -10.0:
                hi += 1
            if freqs[hi] - freqs[lo] > 0:
                f_low = float(freqs[lo])
                f_high = float(freqs[hi])
                bw = f_high - f_low

        # Compact 17-point local curve slice centered at f0 (±12% span) for reference display
        rows.append(
            {
                "W": w_arr[i],
                "L": l_arr[i],
                "feed_y": p_arr[i],
                "er": 3.68,
                "h": 1.61,
                "f_tlm": float(fb),
                "Freq": f0,
                "S_11": s_min,
                "F_min": f_low,
                "F_max": f_high,
                "Band": bw,
                "bw_frac": (bw / f0) if np.isfinite(bw) else np.nan,
                "global_f0": g_f0,
                "global_s11": g_s11,
                "has_higher_mode": bool(abs(g_f0 - f0) / max(0.1, f0) > 0.25 and g_s11 < s_min - 2.0),
            }
        )
    return pd.DataFrame(rows)


def encode_uni(df: pd.DataFrame) -> np.ndarray:
    w = df["W"].values.astype(np.float64)
    l = df["L"].values.astype(np.float64)
    h = df["h"].values.astype(np.float64)
    er = df["er"].values.astype(np.float64)
    ft = df["f_tlm"].values.astype(np.float64)
    inset = df["is_inset"].values.astype(np.float64)
    return np.column_stack(
        [
            np.log(w),
            np.log(l),
            np.log(h),
            er,
            np.log(w / l),
            np.log(w / h),
            np.log(l / h),
            np.log10(ft),
            inset,
        ]
    )


def encode_cst(df: pd.DataFrame) -> np.ndarray:
    w = df["W"].values.astype(np.float64)
    l = df["L"].values.astype(np.float64)
    return np.column_stack(
        [
            np.log(w),
            np.log(l),
            np.log(w / l),
            np.log10(df["f_tlm"].values.astype(np.float64)),
            df["Lf"].values.astype(np.float64) / l,
            df["Lg"].values.astype(np.float64) / l,
            df["X_g"].values.astype(np.float64) / w,
            df["Wg"].values.astype(np.float64) / w,
            df["X"].values.astype(np.float64) / w,
            df["Y"].values.astype(np.float64) / l,
        ]
    )


def encode_openems_coax(df: pd.DataFrame) -> np.ndarray:
    w = df["W"].values.astype(np.float64)
    l = df["L"].values.astype(np.float64)
    p = np.abs(df["feed_y"].values.astype(np.float64))
    ft = df["f_tlm"].values.astype(np.float64)
    p_rel = p / (l / 2.0)
    return np.column_stack(
        [
            np.log(w),
            np.log(l),
            np.log(w / l),
            p_rel,
            np.log(p + 0.1),
            np.log10(ft),
        ]
    )


def eval_freq(y_true: np.ndarray, y_pred: np.ndarray, y_base: np.ndarray) -> dict:
    return {
        "nTest": int(len(y_true)),
        "r2": round(float(r2_score(y_true, y_pred)), 5),
        "maeMhz": round(float(mean_absolute_error(y_true, y_pred) * 1000.0), 2),
        "rmseMhz": round(float(root_mean_squared_error(y_true, y_pred) * 1000.0), 2),
        "mapePct": round(float(np.mean(np.abs(y_pred - y_true) / y_true) * 100.0), 2),
        "baselineBalanis": {
            "r2": round(float(r2_score(y_true, y_base)), 5),
            "maeMhz": round(float(mean_absolute_error(y_true, y_base) * 1000.0), 2),
            "rmseMhz": round(float(root_mean_squared_error(y_true, y_base) * 1000.0), 2),
            "mapePct": round(float(np.mean(np.abs(y_base - y_true) / y_true) * 100.0), 2),
        },
    }


def fit_best_mlp(x_tr: np.ndarray, y_tr: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, hidden: tuple[int, ...], alphas=(1e-4, 5e-4, 2e-3, 1e-2)):
    best = None
    best_rmse = math.inf
    for alpha in alphas:
        mlp = MLPRegressor(
            hidden_layer_sizes=hidden,
            activation="tanh",
            solver="lbfgs",
            alpha=alpha,
            max_iter=2000,
            random_state=SEED,
        )
        mlp.fit(x_tr, y_tr)
        pred = mlp.predict(x_val)
        rmse = float(root_mean_squared_error(y_val, pred))
        if rmse < best_rmse:
            best_rmse = rmse
            best = (mlp, alpha, rmse)
    return best[0], best[1]


def main() -> None:
    print("Loading real full-wave EM datasets...")
    cst = pd.read_csv(CST_PATH)
    cst["er"] = 4.4
    cst["h"] = 1.6
    cst["f_tlm"] = balanis_f0(cst["W"].values, cst["L"].values, 1.6, 4.4)
    cst["bw_valid"] = (
        (cst["Band"] / cst["Freq"] <= 0.08)
        & (cst["Band"] > 0)
        & (cst["F_min"] <= cst["Freq"])
        & (cst["F_max"] >= cst["Freq"])
    )
    cst["bw_frac"] = cst["Band"] / cst["Freq"]

    hf = pd.read_parquet(HF_PATH)
    hf_tm10 = extract_openems_tm10(hf)

    print(f"  CST Microwave Studio : {len(cst)} real inset-fed patches (bw_valid={int(cst['bw_valid'].sum())})")
    print(
        f"  openEMS FDTD         : {len(hf)} total real sweeps -> {len(hf_tm10)} TM10 resonant dips "
        f"(<-5 dB), {int(hf_tm10['bw_frac'].notna().sum())} with -10 dB BW"
    )

    # ------------------------------------------------------------------
    # 1. Unified Real Patch Forward Frequency NN (CST + openEMS TM10)
    #    Strict GroupShuffleSplit by rounded patch width W (unseen geometries!)
    # ------------------------------------------------------------------
    uni = pd.concat(
        [
            cst[["W", "L", "h", "er", "f_tlm", "Freq", "S_11", "Band", "bw_frac"]].assign(
                is_inset=1.0, src="cst", bw_ok=cst["bw_valid"].values
            ),
            hf_tm10[["W", "L", "h", "er", "f_tlm", "Freq", "S_11", "Band", "bw_frac"]].assign(
                is_inset=0.0, src="openems", bw_ok=hf_tm10["bw_frac"].notna().values
            ),
        ],
        ignore_index=True,
    )
    groups_u = (uni["src"] + "_" + uni["W"].round(0).astype(str)).values
    gss_te = GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=SEED)
    trval_idx, te_idx = next(gss_te.split(uni, groups=groups_u))
    gss_va = GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=SEED + 1)
    tr_rel, va_rel = next(gss_va.split(uni.iloc[trval_idx], groups=groups_u[trval_idx]))
    tr_idx, va_idx = trval_idx[tr_rel], trval_idx[va_rel]

    x_u = encode_uni(uni)
    y_u = np.log10(uni["Freq"].values / uni["f_tlm"].values).reshape(-1, 1)
    sx_u = StandardScaler().fit(x_u[tr_idx])
    sy_u = StandardScaler().fit(y_u[tr_idx])
    mlp_u, alpha_u = fit_best_mlp(
        sx_u.transform(x_u[tr_idx]),
        sy_u.transform(y_u[tr_idx]).ravel(),
        sx_u.transform(x_u[va_idx]),
        sy_u.transform(y_u[va_idx]).ravel(),
        hidden=(48, 32),
        alphas=(1e-4, 1e-3, 5e-3, 2e-2),
    )

    # Evaluate on unseen-W test set
    def pred_uni_f0(indices: np.ndarray) -> np.ndarray:
        z = mlp_u.predict(sx_u.transform(x_u[indices]))
        delta = sy_u.inverse_transform(z.reshape(-1, 1)).ravel()
        return uni["f_tlm"].values[indices] * np.power(10.0, delta)

    f_te_true = uni["Freq"].values[te_idx]
    f_te_base = uni["f_tlm"].values[te_idx]
    f_te_pred = pred_uni_f0(te_idx)
    src_te = uni["src"].values[te_idx]
    m_cst_te = src_te == "cst"
    m_hf_te = src_te == "openems"
    metrics_fwd = {
        "split": "strict-grouped-unseen-W",
        "alpha": alpha_u,
        "nTrain": int(len(tr_idx)),
        "nVal": int(len(va_idx)),
        "all": eval_freq(f_te_true, f_te_pred, f_te_base),
        "cst": eval_freq(f_te_true[m_cst_te], f_te_pred[m_cst_te], f_te_base[m_cst_te]),
        "openems": eval_freq(f_te_true[m_hf_te], f_te_pred[m_hf_te], f_te_base[m_hf_te]),
    }
    print("\n[1] Unified Real Forward f0 NN (strict unseen-W test split):")
    for k in ("all", "cst", "openems"):
        m = metrics_fwd[k]
        print(
            f"  {k:8s} (n={m['nTest']:3d}): Balanis MAPE={m['baselineBalanis']['mapePct']:.2f}% "
            f"-> Real NN MAPE={m['mapePct']:.2f}%  MAE={m['maeMhz']:.1f} MHz  R2={m['r2']:.5f}"
        )

    # Also compute random-split reference for comparison
    rng = np.random.default_rng(SEED)
    perm_u = rng.permutation(len(uni))
    ntr_r = int(0.82 * len(perm_u))
    tr_r, te_r = perm_u[:ntr_r], perm_u[ntr_r:]
    sx_ur = StandardScaler().fit(x_u[tr_r])
    sy_ur = StandardScaler().fit(y_u[tr_r])
    mlp_ur = MLPRegressor(hidden_layer_sizes=(48, 32), activation="tanh", solver="lbfgs", alpha=alpha_u, max_iter=2000, random_state=SEED)
    mlp_ur.fit(sx_ur.transform(x_u[tr_r]), sy_ur.transform(y_u[tr_r]).ravel())
    fr_p = uni["f_tlm"].values[te_r] * np.power(10.0, sy_ur.inverse_transform(mlp_ur.predict(sx_ur.transform(x_u[te_r])).reshape(-1, 1)).ravel())
    metrics_fwd["randomSplitReference"] = eval_freq(uni["Freq"].values[te_r], fr_p, uni["f_tlm"].values[te_r])

    # ------------------------------------------------------------------
    # 2. Unified Real -10 dB Bandwidth NN (CST + openEMS valid BW rows)
    # ------------------------------------------------------------------
    bw_df = uni[uni["bw_ok"] & (uni["bw_frac"] > 0.001) & (uni["bw_frac"] < 0.25)].reset_index(drop=True)
    groups_b = (bw_df["src"] + "_" + bw_df["W"].round(0).astype(str)).values
    trv_b, te_b = next(GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=SEED).split(bw_df, groups=groups_b))
    tr_br, va_br = next(GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=SEED + 2).split(bw_df.iloc[trv_b], groups=groups_b[trv_b]))
    tr_b, va_b = trv_b[tr_br], trv_b[va_br]

    x_b = encode_uni(bw_df)
    y_b = np.log10(bw_df["bw_frac"].values).reshape(-1, 1)
    sx_b = StandardScaler().fit(x_b[tr_b])
    sy_b = StandardScaler().fit(y_b[tr_b])
    mlp_b, alpha_b = fit_best_mlp(
        sx_b.transform(x_b[tr_b]),
        sy_b.transform(y_b[tr_b]).ravel(),
        sx_b.transform(x_b[va_b]),
        sy_b.transform(y_b[va_b]).ravel(),
        hidden=(36, 24),
        alphas=(1e-3, 5e-3, 2e-2, 5e-2),
    )
    bw_frac_pred = np.power(10.0, sy_b.inverse_transform(mlp_b.predict(sx_b.transform(x_b[te_b])).reshape(-1, 1)).ravel())
    bw_mhz_true = bw_df["bw_frac"].values[te_b] * bw_df["Freq"].values[te_b] * 1000.0
    bw_mhz_pred = bw_frac_pred * bw_df["Freq"].values[te_b] * 1000.0
    src_b = bw_df["src"].values[te_b]
    metrics_bw = {
        "split": "strict-grouped-unseen-W",
        "alpha": alpha_b,
        "nTrain": int(len(tr_b)),
        "nVal": int(len(va_b)),
        "nTest": int(len(te_b)),
        "all": {
            "r2": round(float(r2_score(bw_mhz_true, bw_mhz_pred)), 4),
            "maeMhz": round(float(mean_absolute_error(bw_mhz_true, bw_mhz_pred)), 2),
            "mapePct": round(float(np.mean(np.abs(bw_mhz_pred - bw_mhz_true) / bw_mhz_true) * 100.0), 1),
        },
        "cst": {
            "nTest": int((src_b == "cst").sum()),
            "r2": round(float(r2_score(bw_mhz_true[src_b == "cst"], bw_mhz_pred[src_b == "cst"])), 4),
            "maeMhz": round(float(mean_absolute_error(bw_mhz_true[src_b == "cst"], bw_mhz_pred[src_b == "cst"])), 2),
        },
        "openems": {
            "nTest": int((src_b == "openems").sum()),
            "r2": round(float(r2_score(bw_mhz_true[src_b == "openems"], bw_mhz_pred[src_b == "openems"])), 4),
            "maeMhz": round(float(mean_absolute_error(bw_mhz_true[src_b == "openems"], bw_mhz_pred[src_b == "openems"])), 2),
        },
    }
    print(f"\n[2] Unified Real -10 dB BW NN (N={len(bw_df)}, unseen-W test n={len(te_b)}):")
    print(f"  ALL: R2={metrics_bw['all']['r2']}  MAE={metrics_bw['all']['maeMhz']} MHz  MAPE={metrics_bw['all']['mapePct']}%")
    print(f"  CST: R2={metrics_bw['cst']['r2']}  MAE={metrics_bw['cst']['maeMhz']} MHz (n={metrics_bw['cst']['nTest']})")
    print(f"  openEMS: R2={metrics_bw['openems']['r2']}  MAE={metrics_bw['openems']['maeMhz']} MHz (n={metrics_bw['openems']['nTest']})")

    # ------------------------------------------------------------------
    # 3. Real CST Full Inset-Fed Geometry NN (W,L,Lf,Lg,X_g,Wg,X,Y -> f0)
    # ------------------------------------------------------------------
    g_c = cst["W"].round(0).astype(str).values
    trv_c, te_c = next(GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=SEED).split(cst, groups=g_c))
    tr_cr, va_cr = next(GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=SEED + 3).split(cst.iloc[trv_c], groups=g_c[trv_c]))
    tr_c, va_c = trv_c[tr_cr], trv_c[va_cr]
    x_c = encode_cst(cst)
    y_c = np.log10(cst["Freq"].values / cst["f_tlm"].values).reshape(-1, 1)
    sx_c = StandardScaler().fit(x_c[tr_c])
    sy_c = StandardScaler().fit(y_c[tr_c])
    mlp_c, alpha_c = fit_best_mlp(
        sx_c.transform(x_c[tr_c]),
        sy_c.transform(y_c[tr_c]).ravel(),
        sx_c.transform(x_c[va_c]),
        sy_c.transform(y_c[va_c]).ravel(),
        hidden=(48, 32),
        alphas=(1e-4, 5e-4, 2e-3, 1e-2, 3e-2),
    )
    fc_true = cst["Freq"].values[te_c]
    fc_base = cst["f_tlm"].values[te_c]
    fc_pred = fc_base * np.power(10.0, sy_c.inverse_transform(mlp_c.predict(sx_c.transform(x_c[te_c])).reshape(-1, 1)).ravel())
    metrics_cst = {
        "split": "strict-grouped-unseen-W",
        "alpha": alpha_c,
        "nTrain": int(len(tr_c)),
        "nVal": int(len(va_c)),
        "f0": eval_freq(fc_true, fc_pred, fc_base),
    }
    print(f"\n[3] Real CST Full Inset-Fed f0 NN (strict unseen-W test n={len(te_c)}):")
    m = metrics_cst["f0"]
    print(
        f"  Balanis MAPE={m['baselineBalanis']['mapePct']:.2f}% ({m['baselineBalanis']['maeMhz']:.1f} MHz) "
        f"-> CST Full NN MAPE={m['mapePct']:.2f}% ({m['maeMhz']:.1f} MHz)  R2={m['r2']:.5f}"
    )

    # ------------------------------------------------------------------
    # 4. Real openEMS Coaxial-Fed NN (W, L, feed_y -> f0_TM10, S11_TM10)
    # ------------------------------------------------------------------
    g_h = hf_tm10["L"].round(1).astype(str).values
    trv_h, te_h = next(GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=SEED).split(hf_tm10, groups=g_h))
    tr_hr, va_hr = next(GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=SEED + 4).split(hf_tm10.iloc[trv_h], groups=g_h[trv_h]))
    tr_h, va_h = trv_h[tr_hr], trv_h[va_hr]
    x_h = encode_openems_coax(hf_tm10)
    y_h = np.column_stack(
        [
            np.log10(hf_tm10["Freq"].values / hf_tm10["f_tlm"].values),
            hf_tm10["S_11"].values,
        ]
    )
    sx_h = StandardScaler().fit(x_h[tr_h])
    sy_h = StandardScaler().fit(y_h[tr_h])
    mlp_h, alpha_h = fit_best_mlp(
        sx_h.transform(x_h[tr_h]),
        sy_h.transform(y_h[tr_h]),
        sx_h.transform(x_h[va_h]),
        sy_h.transform(y_h[va_h]),
        hidden=(40, 28),
        alphas=(1e-3, 5e-3, 2e-2, 5e-2),
    )
    yh_pred = sy_h.inverse_transform(mlp_h.predict(sx_h.transform(x_h[te_h])))
    fh_true = hf_tm10["Freq"].values[te_h]
    fh_base = hf_tm10["f_tlm"].values[te_h]
    fh_pred = fh_base * np.power(10.0, yh_pred[:, 0])
    sh_true = hf_tm10["S_11"].values[te_h]
    sh_pred = yh_pred[:, 1]
    metrics_hf = {
        "split": "strict-grouped-unseen-L",
        "alpha": alpha_h,
        "nTrain": int(len(tr_h)),
        "nVal": int(len(va_h)),
        "f0": eval_freq(fh_true, fh_pred, fh_base),
        "s11": {
            "r2": round(float(r2_score(sh_true, sh_pred)), 4),
            "maeDb": round(float(mean_absolute_error(sh_true, sh_pred)), 2),
            "rmseDb": round(float(root_mean_squared_error(sh_true, sh_pred)), 2),
        },
    }
    print(f"\n[4] Real openEMS Coaxial-Fed TM10 NN (unseen-L test n={len(te_h)}):")
    mh = metrics_hf["f0"]
    print(
        f"  f0 : Balanis MAPE={mh['baselineBalanis']['mapePct']:.2f}% ({mh['baselineBalanis']['maeMhz']:.1f} MHz) "
        f"-> openEMS NN MAPE={mh['mapePct']:.2f}% ({mh['maeMhz']:.1f} MHz)  R2={mh['r2']:.5f}"
    )
    print(f"  S11: R2={metrics_hf['s11']['r2']}  MAE={metrics_hf['s11']['maeDb']} dB  RMSE={metrics_hf['s11']['rmseDb']} dB")

    # ------------------------------------------------------------------
    # 5. Real Inverse Design NN (CST inset-fed: f0 -> W, L, Lf, Lg, Wg)
    # ------------------------------------------------------------------
    x_inv = np.log10(cst["Freq"].values).reshape(-1, 1)
    y_inv = np.column_stack(
        [
            np.log(cst["W"].values),
            np.log(cst["L"].values),
            cst["Lf"].values / cst["L"].values,
            cst["Lg"].values / cst["L"].values,
            cst["Wg"].values / cst["W"].values,
        ]
    )
    perm_i = rng.permutation(len(cst))
    ni_tr, ni_va = int(0.72 * len(perm_i)), int(0.86 * len(perm_i))
    tr_i, va_i, te_i = perm_i[:ni_tr], perm_i[ni_tr:ni_va], perm_i[ni_va:]
    sx_i = StandardScaler().fit(x_inv[tr_i])
    sy_i = StandardScaler().fit(y_inv[tr_i])
    mlp_i, alpha_i = fit_best_mlp(
        sx_i.transform(x_inv[tr_i]),
        sy_i.transform(y_inv[tr_i]),
        sx_i.transform(x_inv[va_i]),
        sy_i.transform(y_inv[va_i]),
        hidden=(32, 24),
        alphas=(1e-3, 5e-3, 2e-2),
    )
    yi_pred = sy_i.inverse_transform(mlp_i.predict(sx_i.transform(x_inv[te_i])))
    w_mae = float(mean_absolute_error(cst["W"].values[te_i], np.exp(yi_pred[:, 0])))
    l_mae = float(mean_absolute_error(cst["L"].values[te_i], np.exp(yi_pred[:, 1])))
    w_r2 = float(r2_score(cst["W"].values[te_i], np.exp(yi_pred[:, 0])))
    l_r2 = float(r2_score(cst["L"].values[te_i], np.exp(yi_pred[:, 1])))
    metrics_inv = {
        "nTrain": int(len(tr_i)),
        "nTest": int(len(te_i)),
        "wR2": round(w_r2, 4),
        "lR2": round(l_r2, 4),
        "wMaeMm": round(w_mae, 2),
        "lMaeMm": round(l_mae, 2),
    }
    print(f"\n[5] Real CST Inverse Design NN (FR-4, f0 -> W,L,Lf,Lg,Wg, test n={len(te_i)}):")
    print(f"  W: R2={w_r2:.4f} MAE={w_mae:.2f} mm | L: R2={l_r2:.4f} MAE={l_mae:.2f} mm")

    # ------------------------------------------------------------------
    # Compact real simulation atlas for "Nearest Real CST / openEMS Match"
    # ------------------------------------------------------------------
    cst_sorted = cst.sort_values("Freq").reset_index(drop=True)
    cst_pick = np.linspace(0, len(cst_sorted) - 1, 28).round().astype(int)
    hf_good = hf_tm10[hf_tm10["S_11"] < -12.0].sort_values("Freq").reset_index(drop=True)
    hf_pick = np.linspace(0, len(hf_good) - 1, 28).round().astype(int)
    atlas = []
    for i in cst_pick:
        r = cst_sorted.iloc[i]
        atlas.append(
            {
                "solver": "CST MWS",
                "feed": "Inset Feed",
                "er": 4.4,
                "h": 1.6,
                "f0": round(float(r["Freq"]), 4),
                "W": round(float(r["W"]), 2),
                "L": round(float(r["L"]), 2),
                "s11": round(float(r["S_11"]), 2),
                "bwMhz": round(float(r["Band"] * 1000.0), 1),
                "lgMm": round(float(r["Lg"]), 2),
                "lfMm": round(float(r["Lf"]), 2),
            }
        )
    for i in hf_pick:
        r = hf_good.iloc[i]
        atlas.append(
            {
                "solver": "openEMS FDTD",
                "feed": "Coaxial Probe",
                "er": 3.68,
                "h": 1.61,
                "f0": round(float(r["Freq"]), 4),
                "W": round(float(r["W"]), 2),
                "L": round(float(r["L"]), 2),
                "s11": round(float(r["S_11"]), 2),
                "bwMhz": round(float(r["Band"] * 1000.0), 1) if np.isfinite(r["Band"]) else None,
                "feedYMm": round(float(r["feed_y"]), 2),
            }
        )

    payload = {
        "version": 4,
        "trainingSource": "real-full-wave-em",
        "syntheticRows": 0,
        "trainedAt": datetime.now(timezone.utc).isoformat(),
        "datasets": [
            {
                "id": "cst-kientvepu",
                "name": "CST Microwave Studio Inset-Fed Patch Dataset",
                "citation": "KientvEPU, Scientific Reports (2026), doi:10.1038/s41598-026-35564-9",
                "url": "https://github.com/KientvEPU/Design-Patch-Antena-with-Machine-Learning",
                "solver": "CST Microwave Studio",
                "substrate": "FR-4 (er=4.4, h=1.6 mm)",
                "feedType": "Inset Feed",
                "totalRows": int(len(cst)),
                "usedForBw": int(cst["bw_valid"].sum()),
                "freqRangeGhz": [round(float(cst["Freq"].min()), 3), round(float(cst["Freq"].max()), 3)],
                "outputsAvailable": ["f0", "S11", "F_min", "F_max", "Bandwidth", "W", "L", "Lf", "Lg", "X_g", "Wg", "X", "Y"],
            },
            {
                "id": "openems-becklabash",
                "name": "Rectangular Patch Antenna Frequency Response Dataset",
                "citation": "LaBash et al., arXiv:2505.18188 (2025), MIT License",
                "url": "https://huggingface.co/datasets/becklabash/rectangular-patch-antenna-freq-response",
                "solver": "openEMS FDTD",
                "substrate": "OSH Park 4-layer (er=3.68, h=1.61 mm)",
                "feedType": "Coaxial Probe",
                "totalRows": int(len(hf)),
                "usedForTm10": int(len(hf_tm10)),
                "usedForBw": int(hf_tm10["bw_frac"].notna().sum()),
                "freqRangeGhz": [round(float(hf_tm10["Freq"].min()), 3), round(float(hf_tm10["Freq"].max()), 3)],
                "outputsAvailable": ["f0 (TM10)", "S11 (1000-pt 1-10 GHz)", "Bandwidth (-10 dB)", "W", "L", "feed_y"],
            },
        ],
        "counts": {
            "totalRealSimulations": int(len(cst) + len(hf)),
            "cstRows": int(len(cst)),
            "openEmsTotalSweeps": int(len(hf)),
            "openEmsTm10Rows": int(len(hf_tm10)),
            "unifiedForwardRows": int(len(uni)),
            "unifiedBwRows": int(len(bw_df)),
        },
        "realTrainedOutputs": ["f0", "BW (-10 dB)", "fLow/fHigh", "S11 (openEMS coax)", "Patch W/L/Lf/Lg (CST FR-4)"],
        "analyticalFallbackOutputs": [
            "S12",
            "S21",
            "S22",
            "Gain",
            "Directivity",
            "Efficiency",
            "HPBW E/H",
            "F/B & SLL",
            "Q-factors",
            "Non-patch topologies",
        ],
        "forwardPatchNet": export_mlp(mlp_u, sx_u, sy_u, "tanh", metrics_fwd),
        "bandwidthNet": export_mlp(mlp_b, sx_b, sy_b, "tanh", metrics_bw),
        "cstInsetNet": export_mlp(mlp_c, sx_c, sy_c, "tanh", metrics_cst),
        "openEmsCoaxNet": export_mlp(mlp_h, sx_h, sy_h, "tanh", metrics_hf),
        "inversePatchNet": export_mlp(mlp_i, sx_i, sy_i, "tanh", metrics_inv),
        "realAtlas": atlas,
    }

    OUT_PATH.write_text(json.dumps(payload, separators=(",", ":")))
    size_kb = OUT_PATH.stat().st_size / 1024.0
    print(f"\nSaved REAL full-wave EM weights -> {OUT_PATH} ({size_kb:.1f} KB, 0 synthetic rows)")


if __name__ == "__main__":
    main()
