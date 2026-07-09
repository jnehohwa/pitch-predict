import { useEffect, useState } from 'react';
import { getAnalysis } from '../api.js';

const CHART_SIZE = 420;
const PADDING = 36;

function scale(value, min, max) {
  if (max === min) return 0.5;
  return (value - min) / (max - min);
}

function CalibrationChart({ calibration }) {
  const inner = CHART_SIZE - PADDING * 2;
  const toX = (v) => PADDING + v * inner;
  const toY = (v) => CHART_SIZE - PADDING - v * inner;
  const maxN = Math.max(...calibration.map((c) => c.n));

  return (
    <svg width={CHART_SIZE} height={CHART_SIZE} role="img" aria-label="Calibration chart">
      <line x1={toX(0)} y1={toY(0)} x2={toX(1)} y2={toY(1)} stroke="var(--border)" strokeDasharray="4 4" />
      <line x1={PADDING} y1={CHART_SIZE - PADDING} x2={CHART_SIZE - PADDING} y2={CHART_SIZE - PADDING} stroke="var(--border)" />
      <line x1={PADDING} y1={PADDING} x2={PADDING} y2={CHART_SIZE - PADDING} stroke="var(--border)" />
      {calibration.map((c, i) => (
        <circle
          key={i}
          cx={toX(c.predicted_avg)}
          cy={toY(c.actual_rate)}
          r={4 + (c.n / maxN) * 8}
          fill="var(--accent)"
          fillOpacity="0.75"
        />
      ))}
      <text x={CHART_SIZE / 2} y={CHART_SIZE - 8} textAnchor="middle" fill="var(--text-muted)" fontSize="11">
        Predicted home win probability
      </text>
      <text x={12} y={CHART_SIZE / 2} textAnchor="middle" fill="var(--text-muted)" fontSize="11"
        transform={`rotate(-90 12 ${CHART_SIZE / 2})`}>
        Actual home win rate
      </text>
    </svg>
  );
}

function TeamScatter({ teamRatings }) {
  const inner = CHART_SIZE - PADDING * 2;
  const attacks = teamRatings.map((t) => t.attack_rating);
  const defenses = teamRatings.map((t) => t.defense_rating);
  const attackMin = Math.min(...attacks), attackMax = Math.max(...attacks);
  const defenseMin = Math.min(...defenses), defenseMax = Math.max(...defenses);

  const toX = (v) => PADDING + scale(v, attackMin, attackMax) * inner;
  // Invert: lower defense_rating (fewer goals conceded) plots higher up.
  const toY = (v) => PADDING + scale(v, defenseMin, defenseMax) * inner;

  const labeled = new Set([
    ...[...teamRatings].sort((a, b) => b.attack_rating - a.attack_rating).slice(0, 4).map((t) => t.team),
    ...[...teamRatings].sort((a, b) => a.defense_rating - b.defense_rating).slice(0, 4).map((t) => t.team),
  ]);

  return (
    <svg width={CHART_SIZE} height={CHART_SIZE} role="img" aria-label="Team attack vs defense scatter">
      <line x1={PADDING} y1={CHART_SIZE - PADDING} x2={CHART_SIZE - PADDING} y2={CHART_SIZE - PADDING} stroke="var(--border)" />
      <line x1={PADDING} y1={PADDING} x2={PADDING} y2={CHART_SIZE - PADDING} stroke="var(--border)" />
      {teamRatings.map((t) => (
        <g key={t.team}>
          <circle cx={toX(t.attack_rating)} cy={toY(t.defense_rating)} r="4" fill="var(--accent)" fillOpacity="0.7" />
          {labeled.has(t.team) && (
            <text x={toX(t.attack_rating) + 6} y={toY(t.defense_rating) + 3} fontSize="10" fill="var(--text)">
              {t.team}
            </text>
          )}
        </g>
      ))}
      <text x={CHART_SIZE / 2} y={CHART_SIZE - 8} textAnchor="middle" fill="var(--text-muted)" fontSize="11">
        Attack rating (expected goals vs. average opponent) &rarr;
      </text>
      <text x={12} y={CHART_SIZE / 2} textAnchor="middle" fill="var(--text-muted)" fontSize="11"
        transform={`rotate(-90 12 ${CHART_SIZE / 2})`}>
        &larr; Better defense (fewer expected goals conceded)
      </text>
    </svg>
  );
}

export default function AnalysisPage() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    getAnalysis()
      .then(setData)
      .catch((err) => setError(err.message));
  }, []);

  if (error) return <p className="state-message error">Couldn't load analysis: {error}</p>;
  if (!data) return <p className="state-message">Loading analysis...</p>;

  const { backtest, rho, team_ratings: teamRatings } = data;

  return (
    <>
      <h1 className="page-title">Analysis</h1>
      <p className="page-subtitle">
        How the model performs, not just what it predicts. Backtested on {backtest.test_matches.toLocaleString()} held-out
        matches the model never trained on{backtest.meets_honesty_bar ? '' : ' (below the usual 300-match bar — read with caution)'}.
      </p>

      <div className="standings-grid" style={{ marginBottom: 40 }}>
        <div className="card group-card">
          <h3>Plain Poisson</h3>
          <table className="standings-table">
            <tbody>
              <tr><td>Accuracy</td><td className="num">{(backtest.plain_poisson.accuracy * 100).toFixed(1)}%</td></tr>
              <tr><td>Brier score</td><td className="num">{backtest.plain_poisson.brier_score.toFixed(4)}</td></tr>
            </tbody>
          </table>
        </div>
        <div className="card group-card">
          <h3>Dixon-Coles (rho = {rho})</h3>
          <table className="standings-table">
            <tbody>
              <tr><td>Accuracy</td><td className="num">{(backtest.dixon_coles.accuracy * 100).toFixed(1)}%</td></tr>
              <tr><td>Brier score</td><td className="num">{backtest.dixon_coles.brier_score.toFixed(4)}</td></tr>
            </tbody>
          </table>
        </div>
      </div>

      <div className="standings-grid">
        <div className="card group-card" style={{ textAlign: 'center' }}>
          <h3>Calibration — is a 70% pick right 70% of the time?</h3>
          <CalibrationChart calibration={backtest.calibration} />
        </div>
        <div className="card group-card" style={{ textAlign: 'center' }}>
          <h3>Team strength: attack vs. defense</h3>
          <TeamScatter teamRatings={teamRatings} />
        </div>
      </div>
    </>
  );
}
