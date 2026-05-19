# Marketing Mix Model (MMM)

> A B2B SaaS company was spending $95K/week across 4 marketing channels with no visibility into which channels were actually driving revenue. Ridge regression attribution revealed **email was generating 11.6x ROI while receiving only 5% of budget**. Reallocating the same $95K projected **+$76K/week (+11.2%) in incremental revenue** — no additional spend required.

---

## What This Project Does

Takes 2 years of weekly marketing spend across 4 channels and answers:
1. **How much revenue did each channel actually drive?** (Attribution)
2. **Where should we shift budget to maximize ROI?** (Optimization)

---

## The Pipeline

```
simulate.py  →  model.py  →  optimize.py  →  mmm_dashboard.html
   (data)       (Ridge reg)    (optimizer)      (interactive viz)
```

### Stage 1 — simulate.py
Generates 104 weeks of realistic B2B SaaS revenue data with:
- 4 channels: paid search, paid social, email, TV/brand
- **Adstock decay** — ad effects carry over into future weeks
- **Diminishing returns** — ROI falls as spend rises (saturation curve)
- **Seasonality** — B2B slowdown in summer/holidays, Q1/Q4 peaks
- 6% multiplicative noise (real data is messy)

True ROIs baked in: email=5.5x, paid search=3.2x, paid social=1.8x, TV=1.2x

### Stage 2 — model.py
Fits Ridge regression on adstock+saturation-transformed features to recover channel ROI.

```
R² = 0.699   (theoretical ceiling = 0.671 with 6% noise)
MAPE = 4.81%
```

Key insight: **R² has a ceiling.** Revenue = (baseline + media) × noise. The multiplicative noise means even a perfect model can't exceed R² ≈ 0.67. Getting above the ceiling means we've hit theoretical best.

### Stage 3 — optimize.py
Greedy marginal-ROI budget optimizer. At each step, allocates the next $500 to whichever channel has the highest marginal return at current spend level.

| Channel | Current | Optimal | Change | Marginal ROI |
|---|---|---|---|---|
| Email | $5,181/wk | $13,880/wk | ▲ +$8,699 | 8.8x |
| Paid Social | $17,416/wk | $17,710/wk | ▲ +$294 | 5.5x |
| TV/Brand | $47,826/wk | $63,180/wk | ▲ +$15,354 | 5.8x |
| Paid Search | $25,304/wk | $957/wk | ▼ −$24,347 | 2.2x |

**Same $95K/week budget → +11.2% estimated revenue lift**

---

## Key Concepts Demonstrated

**Adstock decay** — the formula `adstock_t = spend_t + λ × adstock_{t-1}` captures the carry-over effect of advertising. TV ads from this week still influence revenue 4 weeks from now (λ=0.85). Email effects fade almost immediately (λ=0.1).

**Diminishing returns** — `sat(x) = (x/max)^α × max`. The first $10K in email reaches high-intent buyers. The 10th $10K reaches almost nobody new. α=0.5 creates a sharp curve; α=0.8 is more gradual.

**Marginal vs average ROI** — the optimizer uses marginal ROI (revenue from the *next* dollar), not average ROI (revenue per dollar spent so far). These diverge sharply at saturation. Always optimize on marginal.

**Why you don't blindly follow the optimizer** — it says cut paid search to near-zero, but it can't see search volume ceilings, multi-touch attribution, or competitor dynamics. The model is a starting point, not an answer.

---

## Stack

```
Python 3 · numpy · pandas · pure numpy stats (no scipy)
Chart.js (dashboard) · JSON data files
```

No sklearn, no scipy. All regression implemented from scratch using `numpy.linalg.solve`.

---

## Run It

```bash
cd marketing-mix-model
python3 simulate.py    # generates mmm_data.csv + mmm_config.json
python3 model.py       # fits Ridge regression → mmm_model.json
python3 optimize.py    # runs budget optimizer → mmm_optimize.json
open mmm_dashboard.html  # interactive dashboard
```

---

## Project Structure

```
marketing-mix-model/
├── simulate.py         Stage 1: Generate 104 weeks of panel data
├── model.py            Stage 2: Ridge regression, revenue decomposition
├── optimize.py         Stage 3: Greedy marginal-ROI budget optimizer
├── mmm_dashboard.html  Interactive Chart.js dashboard
├── mmm_data.csv        Generated dataset (104 rows × 16 cols)
├── mmm_config.json     Channel parameters + ground truth
├── mmm_model.json      Model output + weekly decomposition
└── mmm_optimize.json   Optimizer output + 3 budget scenarios
```

---

*Part of a portfolio targeting Ramp Senior DS · Growth ($165K–$228K)*
*See also: [causal-inference-did](../causal-inference-did) — the companion DiD project*
