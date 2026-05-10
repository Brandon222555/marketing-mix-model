import numpy as np
import pandas as pd
import json
from pathlib import Path

BASE_DIR = Path("/sessions/inspiring-awesome-feynman/mnt/data scientiest/marketing-mix-model")

def r_squared(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot

def mean_abs_pct_error(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

def apply_adstock(spend_series, decay):
    adstock = np.zeros(len(spend_series))
    for t in range(len(spend_series)):
        adstock[t] = spend_series[t] + (decay * adstock[t-1] if t > 0 else 0)
    return adstock

def apply_saturation_normalized(adstock_series, alpha):
    max_val = adstock_series.max()
    if max_val == 0:
        return adstock_series
    return (adstock_series / max_val) ** alpha

def ridge_fit(X, y, alpha=10.0):
    n, p = X.shape
    I = np.eye(p)
    I[0, 0] = 0  # don't regularize intercept
    w = np.linalg.solve(X.T @ X + alpha * I, X.T @ y)
    return w

def fit_model():
    print("\n" + "="*60)
    print("MARKETING MIX MODEL — Fit Ridge Regression")
    print("="*60)

    df  = pd.read_csv(BASE_DIR / "mmm_data.csv", parse_dates=["date"])
    cfg = json.loads((BASE_DIR / "mmm_config.json").read_text())
    channels       = list(cfg["channels"].keys())
    true_rois      = {ch: cfg["channels"][ch]["true_roi"]         for ch in channels}
    adstock_decays = {ch: cfg["channels"][ch]["adstock_decay"]    for ch in channels}
    sat_alphas     = {ch: cfg["channels"][ch]["saturation_alpha"] for ch in channels}

    n = len(df)
    print(f"\n  Loaded {n} weeks | {len(channels)} channels")

    print("\n  Building features: spend -> adstock -> saturation [0,1]")
    features     = {}
    adstock_maxs = {}
    for ch in channels:
        spend = df[f"spend_{ch}"].values
        ads   = apply_adstock(spend, adstock_decays[ch])
        adstock_maxs[ch] = float(ads.max())
        sat   = apply_saturation_normalized(ads, sat_alphas[ch])
        features[ch] = sat
        print(f"    {ch:<15}  decay={adstock_decays[ch]}  alpha={sat_alphas[ch]}  range=[{sat.min():.3f},{sat.max():.3f}]")

    X = np.column_stack(
        [np.ones(n)] +
        [features[ch] for ch in channels] +
        [df["seasonality"].values]
    )
    col_names = ["intercept"] + channels + ["seasonality"]
    y = df["revenue"].values

    print(f"\n  Feature matrix: {X.shape}")

    w      = ridge_fit(X, y, alpha=10.0)
    y_pred = X @ w
    r2     = r_squared(y, y_pred)
    mape   = mean_abs_pct_error(y, y_pred)
    residuals = y - y_pred

    print(f"\n  MODEL FIT:")
    print(f"    R2   = {r2:.4f}  (target >0.85)")
    print(f"    MAPE = {mape:.2f}%  (target <15%)")
    print(f"    Residual std = ${residuals.std():,.0f}")

    print(f"\n  COEFFICIENTS:")
    print(f"  {'Variable':<15} {'Coef':>14}")
    print("  " + "-"*30)
    for i, name in enumerate(col_names):
        print(f"  {name:<15} ${w[i]:>13,.0f}")

    print(f"\n  REVENUE DECOMPOSITION (avg weekly):")
    print(f"  {'Channel':<15} {'Contrib/wk':>12} {'% rev':>7} {'TrueROI':>8} {'EstROI':>8}")
    print("  " + "-"*55)

    ch_start = 1
    decomp   = {}
    for i, ch in enumerate(channels):
        col_idx     = ch_start + i
        contrib     = features[ch] * w[col_idx]
        avg_contrib = float(contrib.mean())
        avg_spend   = float(df[f"spend_{ch}"].mean())
        est_roi     = avg_contrib / avg_spend if avg_spend > 0 else 0
        decomp[ch]  = {
            "avg_weekly_contrib": round(avg_contrib, 2),
            "avg_weekly_spend":   round(avg_spend, 2),
            "est_roi":            round(est_roi, 3),
            "true_roi":           true_rois[ch],
            "coef":               round(float(w[col_idx]), 2),
            "adstock_max":        adstock_maxs[ch],
            "adstock_decay":      adstock_decays[ch],
            "sat_alpha":          sat_alphas[ch],
        }

    total_avg_rev   = float(y.mean())
    sorted_est  = sorted(decomp.keys(), key=lambda c: decomp[c]["est_roi"],  reverse=True)
    sorted_true = sorted(decomp.keys(), key=lambda c: decomp[c]["true_roi"], reverse=True)
    total_media = sum(decomp[c]["avg_weekly_contrib"] for c in channels)
    baseline_avg = total_avg_rev - total_media

    for ch in sorted_est:
        d   = decomp[ch]
        pct = d["avg_weekly_contrib"] / total_avg_rev * 100
        print(f"  {ch:<15} ${d['avg_weekly_contrib']:>11,.0f} {pct:>6.1f}%  {d['true_roi']:>6.1f}x  {d['est_roi']:>6.2f}x")

    print(f"  {'baseline':<15} ${baseline_avg:>11,.0f} {baseline_avg/total_avg_rev*100:>6.1f}%")
    print(f"  {'TOTAL':<15} ${total_avg_rev:>11,.0f}  100.0%")

    print(f"\n  ROI RANKING:")
    print(f"    True:  {' > '.join(sorted_true)}")
    print(f"    Model: {' > '.join(sorted_est)}")
    match = sorted_true == sorted_est
    print(f"    Match: {'YES' if match else 'NO (channel bleed is normal in MMM)'}")

    # Build weekly_data for dashboard
    weekly_data = []
    for idx in range(n):
        row = {
            "date":     str(df["date"].iloc[idx].date()),
            "revenue":  float(y[idx]),
            "fitted":   round(float(y_pred[idx]), 2),
            "residual": round(float(residuals[idx]), 2),
            "baseline": round(float(w[0] + df["seasonality"].iloc[idx] * w[-1]), 2),
        }
        for ch in channels:
            col_idx = ch_start + channels.index(ch)
            row[f"contrib_{ch}"] = round(float(features[ch][idx] * w[col_idx]), 2)
            row[f"spend_{ch}"]   = round(float(df[f"spend_{ch}"].iloc[idx]), 2)
        weekly_data.append(row)

    output = {
        "model_fit":        {"r2": round(r2, 4), "mape": round(mape, 2)},
        "intercept":        round(float(w[0]), 2),
        "seasonality_coef": round(float(w[-1]), 2),
        "channels":         decomp,
        "col_order":        channels,
        "weekly_data":      weekly_data,
    }
    out_path = BASE_DIR / "mmm_model.json"
    out_path.write_text(json.dumps(output, indent=2))
    print(f"\n  Saved mmm_model.json")
    print("="*60 + "\n")
    return output

fit_model()
