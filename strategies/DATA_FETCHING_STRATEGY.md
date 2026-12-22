# Selecting Topics
## Step 1: Define the "Universe" Objectively (Avoiding Selection Bias)
Instead of brainstorming famous series, pull your initial candidate list from authoritative, exhaustive Wikipedia taxonomy pages. This ensures you don't miss major regional or emerging championships.
- Source from Wikipedia Categories: Scrape or collect all articles listed under structured categories
- Check Governing Bodies: Cross-reference with lists of championships sanctioned by major governing bodies (FIA, FIM, IMSA, ACO).
- The Result: You will likely start with a clean, unbiased master list of 50 to 150+ active motorsport series.

## Step 2: Filter for "Commercial Viability" (Not Just Raw Clicks)
- Active Status: Filter out defunct series or one-off historical events.
- Data Quality & Completeness: Drop series that lack a dedicated English Wikipedia page or have fewer than 3–5 years of continuous pageview history, as time-series models need sufficient history to detect seasonality.
- Baseline Scale: Set a hard mathematical cutoff. Argue why this cutoff was decided. This immediately weeds out micro-series that can’t support editorial coverage.

## Step 3: Score & Rank with a Weighted Index
$$\text{Score} = w_1(\text{Volume}) + w_2(\text{Growth Rate}) + w_3(\text{Stability/Seasonality}) + w_4(\text{Geographic Fit})$$

## Step 4: Stratified Sampling
stratified sampling guarantees a much more interesting business presentation:
- The "Cash Cows" (Top 3–4 by Volume): High-volume giants that guarantee clicks (e.g., F1, MotoGP, NASCAR).
- The "Rising Stars" (Top 2–3 by Growth Rate): Mid-sized series with the steepest upward trend lines—these are your high-ROI investment opportunities.
- The "Wildcard / Niche" (1–2 with High Off-Season Stability): Smaller series that have fiercely loyal, year-round fanbases (ideal for dedicated paid subscriptions or print specials).
The final topics should be written in config/topics.yaml
