# PitchPredict

A Poisson-goals football prediction model, built from real international match history. Given any matchup, it produces a full scoreline probability matrix and win/draw/loss percentages — explainable end to end, no black box.

## What it does

1. Downloads ~49k historical international match results (1872–present).
2. Fits opponent-adjusted attack/defense ratings for every national team via Poisson regression (the classic Maher 1982 model), weighting recent matches more heavily and down-weighting friendlies.
3. Turns any matchup into expected goals for each side, then a full scoreline matrix (0–7 goals each way) via `scipy.stats.poisson`.
4. Backtests itself on held-out matches (date-based split) and reports accuracy and Brier score, so the model's honesty is checked rather than assumed.
5. Applies a Dixon-Coles correction for the low-score/draw bias plain Poisson misses, and confirms it actually helps on the backtest.
6. Reconstructs the real 2026 World Cup groups and knockout bracket directly from the data (no hardcoded fixtures), then runs a Monte Carlo simulation: thousands of randomly-simulated re-runs of the tournament to get each team's probability of advancing or winning it all — validated retrospectively against the real group-stage outcome, then projected live from the current point in the bracket.
7. Pulls real shot-by-shot data (via StatsBomb's free open data) for the 2022 World Cup, computes actual expected-goals (xG) per team per match, and builds a goals-vs-xG "finishing luck" table. Fits a second, xG-based rating model and checks whether shot-quality data actually beats plain goals at predicting the knockout stage — honestly, on a small sample.
8. Builds a leakage-free feature set (Elo ratings, rolling form, head-to-head history, rest days) and fits an XGBoost classifier, backtested on the exact same held-out matches as the Poisson model, to honestly test whether machine learning actually beats the simple, explainable model here.
9. Serves all of the above through a small web app — a FastAPI backend (`backend/`) that fits the model (plus a second held-out backtest fit) once at startup and exposes it over five endpoints, and a React frontend (`frontend/`) with Standings, Bracket, Matches, Teams, and Analysis pages in a dark, minimal visual style.

## Running the notebook

```bash
pip install -r requirements.txt
jupyter notebook pitchpredict.ipynb
```

Run all cells top to bottom. Two things download data on first run and are cached thereafter:
- `data/results.csv` — the historical match results (~4MB, fast).
- `data/wc2022_events/` — StatsBomb's 2022 World Cup shot data (~200MB across 64 matches, fetched with a modest thread pool and automatic retry/backoff on rate-limiting — can take several minutes the first time). Once fetched, it's distilled into a small `data/wc2022_team_match_stats.csv` and the raw event files aren't touched again.

The three Poisson regression fits (main ratings, backtest ratings, pre-tournament ratings) are also slow the first time — each can take anywhere from under a minute to several minutes depending on machine load, since each fits ~500 parameters over ~95k rows.

## Running the web app

Two processes, in separate terminals:

```bash
# Backend — fits the model once on startup (~30-90s), then serves the API on :8010
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8010

# Frontend — Vite dev server on :5173, proxies /api/* to the backend above
cd frontend
npm install
npm run dev
```

Open the frontend URL Vite prints (typically `http://localhost:5173`). Five pages: Standings,
Bracket, Matches, Teams, and Analysis. The Bracket page's percentages come straight from the
same Poisson + Dixon-Coles model as the notebook, plus a Monte Carlo "who wins it all"
projection reusing the notebook's Step 7 simulation logic; Analysis reruns the notebook's
Step 5/6 held-out backtest live (a second model fit on data before a 2-year-old cutoff) so the
accuracy/Brier numbers shown are always current, not a stale snapshot. `backend/model.py` is a
cleaned-up port of the notebook's core logic — kept separate from `build_notebook.py` on
purpose so the notebook stays a single, self-contained file a beginner can run top to bottom
without any other project files.

## Scope

Covers the entire model ladder from the blueprint, end to end: real-data Poisson regression, an honest backtest, Dixon-Coles correction, Monte Carlo tournament simulation, shot-based xG features, and XGBoost.

**The headline finding of the last step is the doc's own thesis, now backed by a real number**: on the identical 2,025-match backtest, XGBoost (60.5% accuracy, 0.5059 Brier) edges out Dixon-Coles (60.4%, 0.5067) and plain Poisson (60.4%, 0.5069) — a real but tiny improvement, nowhere near large enough to trade away a model where every prediction traces back to a named attack rating, defense rating, and home-advantage number. International football's ~10-games-a-year data volume just doesn't give tree ensembles room to show what they can really do.

Simplifications worth knowing about:
- Knockout ties (level scoreline) are broken with a coin flip — extra time and penalty shootouts aren't modeled.
- The Semifinal/Final pairing (QF1+QF2 → SF1, QF3+QF4 → SF2) is an assumption, since the results dataset has no fixture rows for rounds that haven't been played yet and thus no way to derive the official bracket seeding from data alone.
- The xG-vs-goals model comparison (Step 8) is evaluated on just 16 knockout matches — a genuinely small, illustrative sample, well short of the 300-match honesty bar used everywhere else. In this particular run the plain goals-based model actually out-predicted the xG-based one (56% vs 44% accuracy) — a useful reminder that small-sample comparisons are noisy, not evidence that xG doesn't help in general.
- Own goals aren't counted toward the scoring team's xG (there's no shot to assign xG to), so a team that benefited from an own goal will show real goals slightly ahead of its xG total for reasons unrelated to finishing skill.
- XGBoost's hyperparameters (Step 9) are reasonable, standard defaults, not tuned — tuning against the same backtest used to report the result would risk overstating how well it generalizes.
