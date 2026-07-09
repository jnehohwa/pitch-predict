"""Core PitchPredict model logic, ported from the notebook (pitchpredict.ipynb / build_notebook.py)
so the web app backend can reuse the exact same, already-validated math without re-deriving it.
"""
from collections import defaultdict

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import poisson
from scipy.optimize import minimize_scalar

MIN_APPEARANCES = 20


def add_weights(df, as_of_date, half_life_days=450, friendly_multiplier=0.3):
    df = df.copy()
    days_since = (as_of_date - df["date"]).dt.days.clip(lower=0)
    recency_weight = 0.5 ** (days_since / half_life_days)
    friendly_weight = np.where(df["tournament"].eq("Friendly"), friendly_multiplier, 1.0)
    df["weight"] = recency_weight * friendly_weight
    return df


def drop_sparse_teams(df, min_appearances=MIN_APPEARANCES):
    appearances = pd.concat([df["home_team"], df["away_team"]]).value_counts()
    valid_teams = set(appearances[appearances >= min_appearances].index)
    return df[df["home_team"].isin(valid_teams) & df["away_team"].isin(valid_teams)].reset_index(drop=True)


def build_team_match_rows(df):
    home_rows = df.rename(
        columns={"home_team": "team", "away_team": "opponent", "home_score": "goals"}
    )[["team", "opponent", "goals", "weight"]].copy()
    home_rows["is_home"] = 1

    away_rows = df.rename(
        columns={"away_team": "team", "home_team": "opponent", "away_score": "goals"}
    )[["team", "opponent", "goals", "weight"]].copy()
    away_rows["is_home"] = 0

    return pd.concat([home_rows, away_rows], ignore_index=True)


def fit_ratings(df, as_of_date):
    """Fit team attack/defense ratings using only matches up to as_of_date."""
    df = drop_sparse_teams(df)
    weighted = add_weights(df, as_of_date)
    team_matches = build_team_match_rows(weighted)

    model = smf.glm(
        "goals ~ C(team) + C(opponent) + is_home",
        data=team_matches,
        family=sm.families.Poisson(),
        freq_weights=team_matches["weight"],
    ).fit()

    all_teams = sorted(set(team_matches["team"]) | set(team_matches["opponent"]))
    attack = pd.Series(0.0, index=all_teams)
    defense = pd.Series(0.0, index=all_teams)

    for name, coef in model.params.items():
        if name.startswith("C(team)[T."):
            attack[name[len("C(team)[T."):-1]] = coef
        elif name.startswith("C(opponent)[T."):
            defense[name[len("C(opponent)[T."):-1]] = coef

    ratings = pd.DataFrame({"attack": attack, "defense": defense})
    intercept = model.params["Intercept"]
    home_adv = model.params["is_home"]
    return ratings, intercept, home_adv, weighted


def expected_goals(home_team, away_team, ratings, intercept, home_adv):
    a_home = ratings.loc[home_team, "attack"]
    d_home = ratings.loc[home_team, "defense"]
    a_away = ratings.loc[away_team, "attack"]
    d_away = ratings.loc[away_team, "defense"]

    lam_home = np.exp(intercept + a_home + d_away + home_adv)
    lam_away = np.exp(intercept + a_away + d_home)
    return lam_home, lam_away


def scoreline_matrix(lam_home, lam_away, max_goals=7):
    home_probs = poisson.pmf(np.arange(max_goals + 1), lam_home)
    away_probs = poisson.pmf(np.arange(max_goals + 1), lam_away)
    matrix = np.outer(home_probs, away_probs)
    matrix = matrix / matrix.sum()

    p_home_win = np.tril(matrix, -1).sum()
    p_draw = np.trace(matrix)
    p_away_win = np.triu(matrix, 1).sum()
    return matrix, p_home_win, p_draw, p_away_win


def dixon_coles_tau(x, y, lam_home, lam_away, rho):
    if x == 0 and y == 0:
        return 1 - lam_home * lam_away * rho
    if x == 0 and y == 1:
        return 1 + lam_home * rho
    if x == 1 and y == 0:
        return 1 + lam_away * rho
    if x == 1 and y == 1:
        return 1 - rho
    return 1.0


def scoreline_matrix_dc(lam_home, lam_away, rho, max_goals=7):
    matrix, _, _, _ = scoreline_matrix(lam_home, lam_away, max_goals)
    for x in range(2):
        for y in range(2):
            matrix[x, y] *= dixon_coles_tau(x, y, lam_home, lam_away, rho)
    matrix = np.clip(matrix, 0, None)
    matrix = matrix / matrix.sum()

    p_home_win = np.tril(matrix, -1).sum()
    p_draw = np.trace(matrix)
    p_away_win = np.triu(matrix, 1).sum()
    return matrix, p_home_win, p_draw, p_away_win


def fit_rho(weighted_matches, ratings, intercept, home_adv):
    """MLE for rho, holding attack/defense/home_adv fixed."""
    attack_map, defense_map = ratings["attack"], ratings["defense"]
    lam_h = np.exp(intercept + weighted_matches["home_team"].map(attack_map).values
                    + weighted_matches["away_team"].map(defense_map).values + home_adv)
    lam_a = np.exp(intercept + weighted_matches["away_team"].map(attack_map).values
                    + weighted_matches["home_team"].map(defense_map).values)
    x = weighted_matches["home_score"].values.astype(int)
    y = weighted_matches["away_score"].values.astype(int)
    w = weighted_matches["weight"].values

    def tau_vec(rho):
        out = np.ones_like(lam_h)
        m00, m01 = (x == 0) & (y == 0), (x == 0) & (y == 1)
        m10, m11 = (x == 1) & (y == 0), (x == 1) & (y == 1)
        out = np.where(m00, 1 - lam_h * lam_a * rho, out)
        out = np.where(m01, 1 + lam_h * rho, out)
        out = np.where(m10, 1 + lam_a * rho, out)
        out = np.where(m11, 1 - rho, out)
        return out

    def neg_log_lik(rho):
        t = np.clip(tau_vec(rho), 1e-6, None)
        return -(w * np.log(t)).sum()

    fit = minimize_scalar(neg_log_lik, bounds=(-0.25, 0.25), method="bounded")
    return fit.x


def reconstruct_groups(group_stage_df):
    """Recover the 12 groups from round-robin match pairings — no labels needed in the data."""
    adjacency = defaultdict(set)
    for _, row in group_stage_df.iterrows():
        adjacency[row["home_team"]].add(row["away_team"])
        adjacency[row["away_team"]].add(row["home_team"])

    seen, found_groups = set(), []
    for team in adjacency:
        if team in seen:
            continue
        stack, component = [team], set()
        while stack:
            t = stack.pop()
            if t in component:
                continue
            component.add(t)
            stack.extend(adjacency[t] - component)
        seen |= component
        found_groups.append(sorted(component))

    found_groups.sort(key=lambda g: g[0])
    return found_groups


def real_winner(row):
    return row["home_team"] if row["home_score"] > row["away_score"] else row["away_team"]


def sample_scorelines(matrix, n, rng):
    flat = matrix.flatten()
    draws = rng.choice(len(flat), size=n, p=flat)
    max_goals = matrix.shape[0] - 1
    return draws // (max_goals + 1), draws % (max_goals + 1)


def simulate_knockout_winners(home, away, ratings, intercept, home_adv, rho, n, rng, neutral=True):
    lam_h, lam_a = expected_goals(home, away, ratings, intercept, 0.0 if neutral else home_adv)
    matrix, _, _, _ = scoreline_matrix_dc(lam_h, lam_a, rho)
    home_goals, away_goals = sample_scorelines(matrix, n, rng)

    winners = np.where(home_goals > away_goals, home, np.where(away_goals > home_goals, away, None))
    tied = winners == None  # noqa: E711
    if tied.any():
        winners = winners.astype(object)
        coin = rng.random(tied.sum()) < 0.5
        winners[tied] = np.where(coin, home, away)
    return winners


def simulate_grouped_matches(home_arr, away_arr, ratings, intercept, home_adv, rho, rng, neutral=True):
    """Simulate winners for many (home, away) pairs at once, grouping identical pairings."""
    winners = np.empty(len(home_arr), dtype=object)
    pairing = pd.DataFrame({"home": home_arr, "away": away_arr})
    for (h, a), idx in pairing.groupby(["home", "away"]).groups.items():
        idx = np.array(idx)
        winners[idx] = simulate_knockout_winners(h, a, ratings, intercept, home_adv, rho, len(idx), rng, neutral)
    return winners
