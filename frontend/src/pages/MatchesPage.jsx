import { useEffect, useState } from 'react';
import { getMatches } from '../api.js';

function groupByRound(matches) {
  const order = [];
  const byRound = {};
  for (const match of matches) {
    if (!byRound[match.round]) {
      byRound[match.round] = [];
      order.push(match.round);
    }
    byRound[match.round].push(match);
  }
  return order.map((round) => ({ round, matches: byRound[round] }));
}

export default function MatchesPage() {
  const [matches, setMatches] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    getMatches()
      .then((data) => setMatches(data.matches))
      .catch((err) => setError(err.message));
  }, []);

  if (error) return <p className="state-message error">Couldn't load matches: {error}</p>;
  if (!matches) return <p className="state-message">Loading matches...</p>;

  const rounds = groupByRound(matches);

  return (
    <>
      <h1 className="page-title">Matches</h1>
      <p className="page-subtitle">Every 2026 World Cup match played so far, plus fixtures already scheduled.</p>
      {rounds.map(({ round, matches: roundMatches }) => (
        <div key={round} className="round-group">
          <h3>{round}</h3>
          <div className="match-list">
            {roundMatches.map((match, i) => (
              <div key={i} className="card match-card">
                <div className={`match-row ${match.played && match.home_score > match.away_score ? 'winner' : ''}`}>
                  <span>{match.home_team}</span>
                  <span className="score">{match.played ? match.home_score : ''}</span>
                </div>
                <div className={`match-row ${match.played && match.away_score > match.home_score ? 'winner' : ''}`}>
                  <span>{match.away_team}</span>
                  <span className="score">{match.played ? match.away_score : ''}</span>
                </div>
                <div className="match-meta">
                  <span>{match.date}</span>
                  <span>{match.played ? '' : `${match.city} · upcoming`}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      ))}
    </>
  );
}
