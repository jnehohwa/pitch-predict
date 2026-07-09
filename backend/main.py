"""PitchPredict web API.

Fits the model once at startup (same math as pitchpredict.ipynb Steps 2 and 6), then serves
five read endpoints for the web app: group standings, teams, the full match list, the
knockout bracket (real results where decided, model win-probabilities where not), and a
backtest/analysis summary.
"""
import asyncio
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

import model as m

DATA_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "results.csv"
N_CHAMPION_SIMS = 20000

state = {"ready": False}


def ensure_ready():
    if not state.get("ready"):
        raise HTTPException(status_code=503, detail="Model is still fitting, try again shortly")


def outcome_label(home_score, away_score):
    if home_score > away_score:
        return "home"
    if home_score < away_score:
        return "away"
    return "draw"


def compute_backtest(matches):
    """Same discipline as the notebook's Steps 5-6: fit on everything before a 2-year-old
    cutoff, score only matches after it that the model never saw during fitting."""
    cutoff = matches["date"].max() - pd.DateOffset(years=2)
    train = matches[matches["date"] < cutoff].reset_index(drop=True)
    test = matches[matches["date"] >= cutoff].reset_index(drop=True)

    bt_ratings, bt_intercept, bt_home_adv, bt_weighted = m.fit_ratings(train, cutoff)
    bt_rho = m.fit_rho(bt_weighted, bt_ratings, bt_intercept, bt_home_adv)

    records = []
    for _, row in test.iterrows():
        home, away = row["home_team"], row["away_team"]
        if home not in bt_ratings.index or away not in bt_ratings.index:
            continue
        lam_h, lam_a = m.expected_goals(home, away, bt_ratings, bt_intercept, bt_home_adv)
        _, p_h0, p_d0, p_a0 = m.scoreline_matrix(lam_h, lam_a)
        _, p_h1, p_d1, p_a1 = m.scoreline_matrix_dc(lam_h, lam_a, bt_rho)
        actual = outcome_label(row["home_score"], row["away_score"])
        records.append({
            "actual": actual,
            "p_home_plain": p_h0, "p_draw_plain": p_d0, "p_away_plain": p_a0,
            "p_home_dc": p_h1, "p_draw_dc": p_d1, "p_away_dc": p_a1,
        })

    results = pd.DataFrame(records)

    def summarize(prefix):
        probs = results[[f"p_home_{prefix}", f"p_draw_{prefix}", f"p_away_{prefix}"]].values
        predicted = np.array(["home", "draw", "away"])[probs.argmax(axis=1)]
        accuracy = (predicted == results["actual"]).mean()
        one_hot = pd.get_dummies(results["actual"])[["home", "draw", "away"]].values
        brier = ((probs - one_hot) ** 2).sum(axis=1).mean()
        return {"accuracy": round(float(accuracy), 4), "brier_score": round(float(brier), 4)}

    results["home_win_bucket"] = pd.cut(results["p_home_dc"], bins=np.arange(0, 1.1, 0.1))
    results["is_home_win"] = (results["actual"] == "home").astype(int)
    calibration_df = results.groupby("home_win_bucket", observed=True).agg(
        predicted_avg=("p_home_dc", "mean"), actual_rate=("is_home_win", "mean"), n=("p_home_dc", "size"),
    ).reset_index()

    calibration = [
        {"predicted_avg": round(float(r.predicted_avg), 4), "actual_rate": round(float(r.actual_rate), 4), "n": int(r.n)}
        for r in calibration_df.itertuples()
    ]

    return {
        "test_matches": len(results),
        "meets_honesty_bar": len(results) >= 300,
        "plain_poisson": summarize("plain"),
        "dixon_coles": summarize("dc"),
        "calibration": calibration,
    }


def download_results_csv_if_missing():
    if DATA_PATH.exists():
        return
    print(f"[startup] {DATA_PATH} not found, downloading from {DATA_URL} ...")
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    print("[startup] download complete")


def load_and_fit():
    download_results_csv_if_missing()
    print(f"[startup] loading {DATA_PATH} ...")
    matches = pd.read_csv(DATA_PATH, parse_dates=["date"])
    matches = matches.dropna(subset=["home_score", "away_score"]).sort_values("date").reset_index(drop=True)
    print(f"[startup] {len(matches):,} matches loaded, fitting ratings (this can take 30-90s)...")

    as_of = matches["date"].max()
    ratings, intercept, home_adv, weighted = m.fit_ratings(matches, as_of)
    rho = m.fit_rho(weighted, ratings, intercept, home_adv)
    print(f"[startup] fit done: {len(ratings)} teams rated, rho={rho:.4f}")

    print("[startup] running backtest (a second fit on a held-out window, same as the notebook)...")
    backtest = compute_backtest(matches)
    print(f"[startup] backtest done: {backtest['test_matches']} test matches, "
          f"plain={backtest['plain_poisson']}, dc={backtest['dixon_coles']}")

    wc_raw = pd.read_csv(DATA_PATH, parse_dates=["date"])
    wc_all = wc_raw[
        (wc_raw["tournament"] == "FIFA World Cup") & (wc_raw["date"] >= "2026-01-01")
    ].sort_values("date").reset_index(drop=True)

    group_stage = wc_all.iloc[:72].reset_index(drop=True)
    knockout = wc_all.iloc[72:].reset_index(drop=True)
    groups = m.reconstruct_groups(group_stage)

    champion_odds = compute_champion_odds(ratings, intercept, home_adv, rho, knockout)
    print("[startup] ready")

    state.update({
        "ratings": ratings, "intercept": intercept, "home_adv": home_adv, "rho": rho,
        "wc_all": wc_all, "group_stage": group_stage, "knockout": knockout,
        "groups": groups, "champion_odds": champion_odds, "backtest": backtest,
        "ready": True,
    })


def head_to_head_prob(home, away, ratings, intercept, home_adv, rho, neutral=True):
    """Deterministic win probability for a single knockout match (draw split 50/50, the
    expectation of the coin-flip tie-break used everywhere else in this project)."""
    lam_h, lam_a = m.expected_goals(home, away, ratings, intercept, 0.0 if neutral else home_adv)
    _, p_home, p_draw, p_away = m.scoreline_matrix_dc(lam_h, lam_a, rho)
    return p_home + 0.5 * p_draw, p_away + 0.5 * p_draw


def compute_champion_odds(ratings, intercept, home_adv, rho, knockout):
    """Full Monte Carlo tournament-winner distribution — same approach as the notebook's
    live simulation (Step 7), accounting for every possible path, not just the favorite's."""
    round_of_16 = knockout.iloc[16:24].reset_index(drop=True)
    quarterfinals = knockout.iloc[24:].reset_index(drop=True)

    r16_pending = round_of_16[round_of_16["home_score"].isna()]
    if r16_pending.empty or len(quarterfinals) < 3:
        return []  # tournament already past this stage or data shape unexpected; skip gracefully

    rng = np.random.default_rng(2026)
    pending_pairs = list(zip(r16_pending["home_team"], r16_pending["away_team"]))

    r16_winner_a = m.simulate_knockout_winners(*pending_pairs[0], ratings, intercept, home_adv, rho, N_CHAMPION_SIMS, rng)
    r16_winner_b = m.simulate_knockout_winners(*pending_pairs[1], ratings, intercept, home_adv, rho, N_CHAMPION_SIMS, rng)

    qf_fixed = list(zip(quarterfinals["home_team"], quarterfinals["away_team"]))
    qf1 = m.simulate_knockout_winners(*qf_fixed[0], ratings, intercept, home_adv, rho, N_CHAMPION_SIMS, rng)
    qf2 = m.simulate_knockout_winners(*qf_fixed[1], ratings, intercept, home_adv, rho, N_CHAMPION_SIMS, rng)
    qf3 = m.simulate_knockout_winners(*qf_fixed[2], ratings, intercept, home_adv, rho, N_CHAMPION_SIMS, rng)
    qf4 = m.simulate_grouped_matches(r16_winner_a, r16_winner_b, ratings, intercept, home_adv, rho, rng)

    sf1 = m.simulate_grouped_matches(qf1, qf2, ratings, intercept, home_adv, rho, rng)
    sf2 = m.simulate_grouped_matches(qf3, qf4, ratings, intercept, home_adv, rho, rng)
    champion = m.simulate_grouped_matches(sf1, sf2, ratings, intercept, home_adv, rho, rng)

    counts = pd.Series(champion).value_counts(normalize=True).sort_values(ascending=False)
    return [{"team": team, "probability": round(float(prob), 4)} for team, prob in counts.items()]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Run the fit in the background instead of blocking startup: on a slow or
    # resource-constrained host, the fit can take minutes, and a platform's health check
    # needs a response well before that or the deploy gets marked as failed.
    loop = asyncio.get_running_loop()
    loop.run_in_executor(None, load_and_fit)
    yield


app = FastAPI(title="PitchPredict API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)


@app.get("/")
def health():
    return {"status": "ready" if state.get("ready") else "starting"}


def compute_group_records(group_stage, groups):
    """Per-team P/W/D/L/GF/GA/Pts within its own group, from real results only."""
    records = {}
    for i, group in enumerate(groups):
        label = chr(ord("A") + i)
        stats = {t: {"team": t, "group": label, "played": 0, "won": 0, "drawn": 0, "lost": 0,
                      "goals_for": 0, "goals_against": 0, "points": 0} for t in group}

        fixtures = group_stage[group_stage["home_team"].isin(group) & group_stage["away_team"].isin(group)]
        for _, row in fixtures.iterrows():
            home, away = row["home_team"], row["away_team"]
            hg, ag = int(row["home_score"]), int(row["away_score"])
            for team, gf, ga in ((home, hg, ag), (away, ag, hg)):
                stats[team]["played"] += 1
                stats[team]["goals_for"] += gf
                stats[team]["goals_against"] += ga
                if gf > ga:
                    stats[team]["won"] += 1
                    stats[team]["points"] += 3
                elif gf < ga:
                    stats[team]["lost"] += 1
                else:
                    stats[team]["drawn"] += 1
                    stats[team]["points"] += 1

        for t, r in stats.items():
            r["goal_diff"] = r["goals_for"] - r["goals_against"]
            records[t] = r

    return records


def compute_team_status(knockout, all_teams):
    """Furthest round reached per team, using only real match data (no model needed)."""
    round_of_32 = knockout.iloc[:16].reset_index(drop=True)
    round_of_16 = knockout.iloc[16:24].reset_index(drop=True)
    quarterfinals = knockout.iloc[24:].reset_index(drop=True)

    def teams_in(df):
        return set(df["home_team"]) | set(df["away_team"])

    def find_row(df, team):
        matches = df[(df["home_team"] == team) | (df["away_team"] == team)]
        return matches.iloc[0] if len(matches) else None

    def won(row, team):
        if row["home_team"] == team:
            return row["home_score"] > row["away_score"]
        return row["away_score"] > row["home_score"]

    r32_teams, r16_teams, qf_teams = teams_in(round_of_32), teams_in(round_of_16), teams_in(quarterfinals)

    status = {}
    for team in all_teams:
        if team not in r32_teams:
            status[team] = {"stage": "Group Stage", "alive": False}
            continue

        r32_row = find_row(round_of_32, team)
        if team not in r16_teams:
            decided = not pd.isna(r32_row["home_score"])
            status[team] = {"stage": "Round of 32", "alive": not decided}
            continue

        r16_row = find_row(round_of_16, team)
        r16_decided = not pd.isna(r16_row["home_score"])
        if team not in qf_teams:
            status[team] = {"stage": "Round of 16", "alive": not r16_decided}
            continue

        qf_row = find_row(quarterfinals, team)
        qf_decided = not pd.isna(qf_row["home_score"])
        if qf_decided and not won(qf_row, team):
            status[team] = {"stage": "Quarter-final", "alive": False}
        else:
            status[team] = {"stage": "Quarter-final", "alive": True}

    return status


@app.get("/api/standings")
def get_standings():
    ensure_ready()
    group_stage = state["group_stage"]
    groups = state["groups"]
    records = compute_group_records(group_stage, groups)

    result = []
    for i, group in enumerate(groups):
        label = chr(ord("A") + i)
        rows = [records[t] for t in group]
        rows.sort(key=lambda r: (-r["points"], -r["goal_diff"], -r["goals_for"]))
        result.append({"label": label, "teams": rows})

    return {"groups": result}


@app.get("/api/teams")
def get_teams():
    ensure_ready()
    ratings, intercept = state["ratings"], state["intercept"]
    group_stage, groups, knockout = state["group_stage"], state["groups"], state["knockout"]

    all_teams = [t for g in groups for t in g]
    records = compute_group_records(group_stage, groups)
    status = compute_team_status(knockout, all_teams)

    # Expected goals for/against vs an average opponent at a neutral venue — a more readable
    # stand-in for the raw log-scale attack/defense coefficients used everywhere else.
    expected_goals_for = np.exp(intercept + ratings["attack"])
    expected_goals_against = np.exp(intercept + ratings["defense"])

    teams = []
    for team in all_teams:
        record = records[team]
        teams.append({
            **record,
            "status": status[team]["stage"],
            "eliminated": not status[team]["alive"],
            "attack_rating": round(float(expected_goals_for.loc[team]), 2),
            "defense_rating": round(float(expected_goals_against.loc[team]), 2),
        })

    STAGE_ORDER = {"Quarter-final": 0, "Round of 16": 1, "Round of 32": 2, "Group Stage": 3}
    teams.sort(key=lambda t: (t["eliminated"], STAGE_ORDER[t["status"]], -t["attack_rating"]))

    return {"teams": teams}


@app.get("/api/matches")
def get_matches():
    ensure_ready()
    wc_all = state["wc_all"]
    round_boundaries = [
        (72, "Group Stage"), (16, "Round of 32"), (8, "Round of 16"),
        (4, "Quarter-final"), (2, "Semi-final"), (2, "Final"),
    ]

    rounds, offset = [], 0
    for size, _ in round_boundaries:
        rounds.extend([_] * size)
        offset += size
    rounds += ["Final"] * max(0, len(wc_all) - len(rounds))  # safety net if data grows

    matches = []
    for i, row in wc_all.iterrows():
        played = not pd.isna(row["home_score"])
        matches.append({
            "date": row["date"].strftime("%Y-%m-%d"),
            "round": rounds[i] if i < len(rounds) else "Final",
            "home_team": row["home_team"],
            "away_team": row["away_team"],
            "home_score": int(row["home_score"]) if played else None,
            "away_score": int(row["away_score"]) if played else None,
            "played": played,
            "city": row["city"],
        })

    return {"matches": matches}


@app.get("/api/bracket")
def get_bracket():
    ensure_ready()
    ratings, intercept, home_adv, rho = state["ratings"], state["intercept"], state["home_adv"], state["rho"]
    knockout = state["knockout"]

    round_of_32 = knockout.iloc[:16].reset_index(drop=True)
    round_of_16 = knockout.iloc[16:24].reset_index(drop=True)
    quarterfinals = knockout.iloc[24:].reset_index(drop=True)

    def match_entry(home, away, home_score=None, away_score=None):
        decided = home_score is not None
        entry = {"home": home, "away": away, "decided": decided}
        if decided:
            entry["home_score"] = int(home_score)
            entry["away_score"] = int(away_score)
        else:
            home_prob, away_prob = head_to_head_prob(home, away, ratings, intercept, home_adv, rho)
            entry["home_win_prob"] = round(float(home_prob), 4)
            entry["away_win_prob"] = round(float(away_prob), 4)
        return entry

    rounds = []

    rounds.append({"name": "Round of 32", "matches": [
        match_entry(r["home_team"], r["away_team"], r["home_score"], r["away_score"])
        for _, r in round_of_32.iterrows()
    ]})

    r16_matches = []
    for _, r in round_of_16.iterrows():
        played = not pd.isna(r["home_score"])
        r16_matches.append(match_entry(
            r["home_team"], r["away_team"],
            r["home_score"] if played else None, r["away_score"] if played else None,
        ))
    rounds.append({"name": "Round of 16", "matches": r16_matches})

    qf_matches = []
    for _, r in quarterfinals.iterrows():
        played = not pd.isna(r["home_score"])
        qf_matches.append(match_entry(
            r["home_team"], r["away_team"],
            r["home_score"] if played else None, r["away_score"] if played else None,
        ))

    # QF4: formed from the model's favorite in each pending Round-of-16 match (greedy pick,
    # same visual pattern as the reference bracket — the aggregate championship odds below
    # account for every path, not just this one).
    pending = round_of_16[round_of_16["home_score"].isna()]
    qf4_note = None
    if len(pending) == 2:
        (h1, a1), (h2, a2) = zip(pending["home_team"], pending["away_team"])
        p1_home, p1_away = head_to_head_prob(h1, a1, ratings, intercept, home_adv, rho)
        p2_home, p2_away = head_to_head_prob(h2, a2, ratings, intercept, home_adv, rho)
        pick1 = h1 if p1_home >= p1_away else a1
        pick2 = h2 if p2_home >= p2_away else a2
        qf_matches.append(match_entry(pick1, pick2))
        qf4_note = f"{pick1} and {pick2} are the model's picks to win their Round of 16 matches"
    rounds.append({"name": "Quarter-final", "matches": qf_matches})

    # Semifinals and Final: chain the greedy pick forward through each undecided match.
    def advance(entry):
        if entry["decided"]:
            return entry["home"] if entry["home_score"] > entry["away_score"] else entry["away"]
        return entry["home"] if entry["home_win_prob"] >= entry["away_win_prob"] else entry["away"]

    sf1 = match_entry(advance(qf_matches[0]), advance(qf_matches[1]))
    sf2 = match_entry(advance(qf_matches[2]), advance(qf_matches[3]))
    rounds.append({"name": "Semi-final", "matches": [sf1, sf2]})

    final = match_entry(advance(sf1), advance(sf2))
    rounds.append({"name": "Final", "matches": [final]})

    return {
        "rounds": rounds,
        "champion_odds": state["champion_odds"],
        "assumptions": [
            "Semifinal pairing (QF1+QF2 -> SF1, QF3+QF4 -> SF2) is assumed: the results data "
            "has no fixture rows yet for rounds that haven't been played, so the official "
            "bracket seeding can't be derived from it.",
            "Extra time and penalty shootouts aren't modeled; a level scoreline is split "
            "50/50 between the two teams.",
            "Quarter-final, Semi-final, and Final matchups beyond the first three fixed QF "
            "games show the model's single most-likely path. The championship odds below "
            "instead account for every possible path via Monte Carlo simulation.",
        ],
    }


@app.get("/api/analysis")
def get_analysis():
    ensure_ready()
    ratings, intercept = state["ratings"], state["intercept"]
    groups = state["groups"]

    expected_goals_for = np.exp(intercept + ratings["attack"])
    expected_goals_against = np.exp(intercept + ratings["defense"])

    wc_teams = [t for g in groups for t in g]
    team_ratings = [
        {
            "team": t,
            "attack_rating": round(float(expected_goals_for.loc[t]), 2),
            "defense_rating": round(float(expected_goals_against.loc[t]), 2),
        }
        for t in wc_teams
    ]

    return {
        "backtest": state["backtest"],
        "rho": round(float(state["rho"]), 4),
        "team_ratings": team_ratings,
    }
