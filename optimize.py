"""
Marketing Mix Model — Stage 3: Budget Optimizer
=================================================
Finds the optimal weekly budget split across channels
by maximizing steady-state marginal ROI.
"""

import numpy as np
import json
from pathlib import Path

BASE_DIR = Path("/sessions/inspiring-awesome-feynman/mnt/data scientiest/marketing-mix-model")


def apply_adstock(spend_arr, decay):
    a = np.zeros(len(spend_arr))
    for t in range(len(spend_arr)):
        a[t] = spend_arr[t] + (decay * a[t-1] if t > 0 else 0)
    return a


def sat_curve(v, alpha, mx):
    if mx == 0: return 0.0
    return (v / mx) ** alpha * mx


def steady_state_revenue(weekly_spend, ch_params, n_warmup=52):
    """Avg weekly revenue at steady-state for a given spend level."""
    sp   = np.full(n_warmup, weekly_spend)
    ads  = apply_adstock(sp, ch_params["adstock_decay"])
    p    = ch_params
    revs = [sat_curve(a, p["sat_alpha"], p["adstock_max"]) * p["coef"] for a in ads]
    return float(np.mean(revs[-10:]))   # last 10 weeks = steady state


def marginal_roi(weekly_spend, ch_params, delta=500):
    """Weekly marginal ROI: extra revenue per extra $ spent at steady state."""
    r0 = steady_state_revenue(weekly_spend,         ch_params)
    r1 = steady_state_revenue(weekly_spend + delta, ch_params)
    return (r1 - r0) / delta


def greedy_optimize(total_budget, model_data, n_steps=200):
    """
    Greedy marginal-ROI allocation.

    Split total_budget into n_steps increments.
    At each step, add one increment to the channel with highest marginal ROI.
    """
    channels = model_data["col_order"]
    ch_p     = model_data["channels"]
    step     = total_budget / n_steps
    spend    = {ch: 0.0 for ch in channels}
    history  = []

    for s in range(n_steps):
        mrs   = {ch: marginal_roi(spend[ch], ch_p[ch]) for ch in channels}
        best  = max(mrs, key=lambda c: mrs[c])
        spend[best] += step
        history.append({
            "step":         s + 1,
            "budget_used":  round(sum(spend.values()), 2),
            "best_channel": best,
            "marginal_roi": round(mrs[best], 4),
            **{f"spend_{ch}": round(spend[ch], 2) for ch in channels},
        })

    return spend, history


def run_optimizer():
    print(f"\n{'='*60}")
    print("MARKETING MIX MODEL — Budget Optimizer")
    print(f"{'='*60}")

    model_data = json.loads((BASE_DIR / "mmm_model.json").read_text())
    channels   = model_data["col_order"]
    ch_p       = model_data["channels"]

    current  = {ch: ch_p[ch]["avg_weekly_spend"] for ch in channels}
    total_bud = sum(current.values())

    print(f"\n  Weekly budget: ${total_bud:,.0f}")

    # Marginal ROI at current spend
    print(f"\n  MARGINAL ROI AT CURRENT SPEND:")
    print(f"  {'Channel':<15} {'Current $/wk':>14} {'Marginal ROI':>14}  Insight")
    print(f"  {'-'*62}")
    for ch in channels:
        mr = marginal_roi(current[ch], ch_p[ch])
        if mr > 6:    insight = "Severely underfunded ▲▲"
        elif mr > 3:  insight = "Underfunded ▲"
        elif mr > 1.5: insight = "About right —"
        else:         insight = "Overfunded ▼"
        print(f"  {ch:<15} ${current[ch]:>13,.0f} {mr:>13.2f}x  {insight}")

    # Optimize across 3 budget scenarios
    scenarios = {
        "reallocation":    total_bud,
        "plus_20pct":  total_bud * 1.20,
        "plus_50pct":  total_bud * 1.50,
    }

    results = {}
    for name, budget in scenarios.items():
        opt, history = greedy_optimize(budget, model_data, n_steps=200)

        # Revenue estimate
        cur_rev = sum(steady_state_revenue(current[ch], ch_p[ch])  for ch in channels)
        opt_rev = sum(steady_state_revenue(opt[ch],     ch_p[ch])  for ch in channels)
        lift    = (opt_rev - cur_rev) / cur_rev * 100 if cur_rev > 0 else 0

        results[name] = {
            "total_budget":       round(budget, 2),
            "optimal_spend":      {ch: round(opt[ch], 2) for ch in channels},
            "weekly_revenue_lift": round(opt_rev - cur_rev, 2),
            "lift_pct":           round(lift, 2),
            "history":            history,
        }

        print(f"\n  {name.upper()} — ${budget:,.0f}/week")
        print(f"  {'Channel':<15} {'Current':>10} {'Optimal':>10} {'Δ':>10}  {'%budget':>8}")
        print(f"  {'-'*57}")
        for ch in channels:
            cur_s = current[ch]
            opt_s = opt[ch]
            delta = opt_s - cur_s
            pct   = opt_s / budget * 100
            arrow = "▲" if delta > 100 else ("▼" if delta < -100 else "—")
            print(f"  {ch:<15} ${cur_s:>9,.0f} ${opt_s:>9,.0f} {arrow}${abs(delta):>7,.0f}  {pct:>7.1f}%")
        print(f"\n  Estimated weekly revenue lift: +${opt_rev-cur_rev:,.0f} ({lift:+.1f}%)")

    out = {"current_spend": current, "scenarios": results}
    (BASE_DIR / "mmm_optimize.json").write_text(json.dumps(out, indent=2))
    print(f"\n  Saved mmm_optimize.json")
    print(f"{'='*60}\n")
    return out


run_optimizer()
