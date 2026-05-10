"""
Marketing Mix Model — Stage 1: Simulate Data
=============================================
Generates 104 weeks (2 years) of realistic marketing spend + revenue data
for a B2B SaaS company similar to Ramp.

Channels:
  - paid_search:  Google/Bing ads, fast response, high intent
  - paid_social:  LinkedIn/Meta, slower response, brand awareness
  - email:        Low cost, high ROI, diminishing at volume
  - tv_brand:     TV/podcast sponsorships, slow decay, mass reach
  - organic:      SEO baseline (not controllable spend)

Key concepts demonstrated:
  - Adstock decay: ad effect carries over into future weeks
  - Diminishing returns (saturation): ROI falls as spend rises
  - Seasonality: B2B slows in summer + holiday weeks
  - Noise: real data is messy — revenue ≠ perfect model output
  - Baseline: revenue that would happen with zero marketing
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from datetime import datetime, timedelta

BASE_DIR = Path(__file__).parent
np.random.seed(42)


# ─── Channel parameters ───────────────────────────────────────────────────────
# These define the "true" underlying model we'll try to recover with regression
CHANNELS = {
    "paid_search": {
        "weekly_budget":   25_000,   # avg weekly spend
        "budget_noise":    0.4,      # how much spend varies week to week
        "true_roi":        3.2,      # $3.20 revenue per $1 spend (before adstock)
        "adstock_decay":   0.3,      # fast decay — search intent is immediate
        "saturation_alpha": 0.7,     # moderate diminishing returns
        "color":           "#3b82f6",
    },
    "paid_social": {
        "weekly_budget":   15_000,
        "budget_noise":    0.5,
        "true_roi":        1.8,      # lower ROI — brand awareness, not intent
        "adstock_decay":   0.6,      # slower decay — brand sticks longer
        "saturation_alpha": 0.6,
        "color":           "#8b5cf6",
    },
    "email": {
        "weekly_budget":   5_000,
        "budget_noise":    0.2,
        "true_roi":        5.5,      # highest ROI — low cost channel
        "adstock_decay":   0.1,      # very fast decay — email is immediate
        "saturation_alpha": 0.5,     # strong diminishing returns at volume
        "color":           "#22c55e",
    },
    "tv_brand": {
        "weekly_budget":   40_000,
        "budget_noise":    0.6,      # big campaigns, sporadic
        "true_roi":        1.2,      # low direct ROI but long lasting
        "adstock_decay":   0.85,     # very slow decay — brand awareness lingers
        "saturation_alpha": 0.8,
        "color":           "#f59e0b",
    },
}

BASELINE_REVENUE  = 180_000   # weekly revenue with zero marketing
SEASONALITY_SCALE = 0.20      # ±20% seasonal swing
NOISE_SCALE       = 0.06      # 6% random noise on revenue


# ─── Adstock transformation ───────────────────────────────────────────────────
def apply_adstock(spend_series, decay):
    """
    Transform raw spend into adstock (carry-over adjusted spend).

    Formula: adstock_t = spend_t + decay × adstock_{t-1}

    Example with decay=0.6:
      Week 1: spend=100 → adstock=100
      Week 2: spend=0   → adstock=60   (60% of last week's effect remains)
      Week 3: spend=0   → adstock=36   (60% of 60)
      Week 4: spend=0   → adstock=21.6 (still some effect!)

    Without adstock: week 2-4 would show 0 marketing effect.
    With adstock: the lagged influence is captured correctly.
    """
    adstock = np.zeros(len(spend_series))
    for t in range(len(spend_series)):
        if t == 0:
            adstock[t] = spend_series[t]
        else:
            adstock[t] = spend_series[t] + decay * adstock[t-1]
    return adstock


# ─── Saturation (diminishing returns) ────────────────────────────────────────
def apply_saturation(adstock_series, alpha):
    """
    Transform adstock into saturated adstock using power function.

    Formula: saturated = adstock ^ alpha   (where 0 < alpha < 1)

    alpha=1.0 → linear (no diminishing returns)
    alpha=0.5 → square root curve (strong diminishing returns)
    alpha=0.7 → moderate diminishing returns

    Intuition: the first $10K of search ads reaches high-intent buyers.
    The next $10K reaches less-intent buyers. The 10th $10K is mostly waste.
    """
    # Normalize first so saturation is scale-invariant
    max_val = adstock_series.max()
    if max_val == 0:
        return adstock_series
    normalized = adstock_series / max_val
    saturated  = normalized ** alpha
    return saturated * max_val   # rescale back


# ─── Seasonality ─────────────────────────────────────────────────────────────
def make_seasonality(n_weeks, start_date):
    """
    B2B SaaS seasonality:
    - Strong Q1 (Jan-Mar): budget season, lots of new contracts
    - Weak Q3 (Jul-Aug): summer slowdown
    - Strong Q4 (Oct-Nov): year-end push
    - Dead Q4 end (Dec 25-Jan 1): holiday shutdown
    """
    dates = [start_date + timedelta(weeks=i) for i in range(n_weeks)]
    seasonality = np.ones(n_weeks)
    for i, d in enumerate(dates):
        month = d.month
        week  = d.isocalendar()[1]
        if month in [1, 2, 3]:      seasonality[i] = 1.15   # Q1 budget season
        elif month in [7, 8]:        seasonality[i] = 0.82   # summer slowdown
        elif month in [10, 11]:      seasonality[i] = 1.12   # Q4 push
        elif month == 12 and d.day > 20: seasonality[i] = 0.65  # holiday
        else:                        seasonality[i] = 1.0
    return seasonality


# ─── Main simulation ──────────────────────────────────────────────────────────
def simulate():
    N_WEEKS    = 104
    start_date = datetime(2024, 1, 1)

    print(f"\n{'='*55}")
    print("MARKETING MIX MODEL — Simulate Data")
    print(f"{'='*55}")
    print(f"  Simulating {N_WEEKS} weeks of marketing + revenue data")
    print(f"  Channels: {', '.join(CHANNELS.keys())}")

    weeks = [start_date + timedelta(weeks=i) for i in range(N_WEEKS)]
    data  = {"date": weeks}

    # Simulate spend per channel
    channel_contributions = {}
    total_media_revenue   = np.zeros(N_WEEKS)

    for ch, params in CHANNELS.items():
        # Random weekly spend around budget
        spend = np.random.lognormal(
            mean  = np.log(params["weekly_budget"]),
            sigma = params["budget_noise"],
            size  = N_WEEKS
        )
        spend = np.maximum(spend, 0)

        # Apply adstock + saturation
        adstocked  = apply_adstock(spend, params["adstock_decay"])
        saturated  = apply_saturation(adstocked, params["saturation_alpha"])

        # Revenue contribution = saturated adstock × true ROI × spend scale
        contribution = saturated * params["true_roi"]

        data[f"spend_{ch}"]        = spend.round(2)
        data[f"adstock_{ch}"]      = adstocked.round(2)
        data[f"contribution_{ch}"] = contribution.round(2)
        channel_contributions[ch]  = contribution
        total_media_revenue       += contribution

    # Seasonality + baseline + noise
    seasonality   = make_seasonality(N_WEEKS, start_date)
    baseline      = BASELINE_REVENUE * seasonality
    noise         = np.random.normal(1, NOISE_SCALE, N_WEEKS)
    revenue       = (baseline + total_media_revenue) * noise
    revenue       = np.maximum(revenue, 0).round(2)

    data["seasonality"]  = seasonality.round(4)
    data["revenue"]      = revenue
    data["baseline_rev"] = baseline.round(2)

    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["date"])

    # Summary
    total_spend = sum(df[f"spend_{ch}"].sum() for ch in CHANNELS)
    print(f"\n  SPEND SUMMARY (2 years):")
    print(f"  {'Channel':<15} {'Total Spend':>13} {'Avg/Week':>11} {'True ROI':>9}")
    print(f"  {'-'*52}")
    for ch, params in CHANNELS.items():
        ts = df[f"spend_{ch}"].sum()
        aw = df[f"spend_{ch}"].mean()
        print(f"  {ch:<15} ${ts:>12,.0f} ${aw:>10,.0f} {params['true_roi']:>8.1f}x")
    print(f"  {'TOTAL':<15} ${total_spend:>12,.0f}")
    print(f"\n  Total revenue generated: ${revenue.sum():>12,.0f}")
    print(f"  Avg weekly revenue:      ${revenue.mean():>12,.0f}")

    # Save
    df.to_csv(BASE_DIR / "mmm_data.csv", index=False)
    config = {"channels": CHANNELS, "baseline_revenue": BASELINE_REVENUE,
              "n_weeks": N_WEEKS, "start_date": str(start_date.date())}
    (BASE_DIR / "mmm_config.json").write_text(json.dumps(config, indent=2, default=str))
    print(f"\n  Saved mmm_data.csv + mmm_config.json")
    print(f"{'='*55}\n")
    return df


if __name__ == "__main__":
    simulate()
