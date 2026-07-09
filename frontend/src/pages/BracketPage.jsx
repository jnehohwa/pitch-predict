import { useEffect, useState } from 'react';
import { getBracket } from '../api.js';

function BracketMatch({ match }) {
  if (match.decided) {
    const homeWon = match.home_score > match.away_score;
    const awayWon = match.away_score > match.home_score;
    return (
      <div className="card bracket-match">
        <div className={`bracket-side ${homeWon ? 'favorite' : ''}`}>
          <span>{match.home}</span>
          <span className="value">{match.home_score}</span>
        </div>
        <div className={`bracket-side ${awayWon ? 'favorite' : ''}`}>
          <span>{match.away}</span>
          <span className="value">{match.away_score}</span>
        </div>
      </div>
    );
  }

  const homeFavorite = match.home_win_prob >= match.away_win_prob;
  return (
    <div className="card bracket-match">
      <div className={`bracket-side ${homeFavorite ? 'favorite' : ''}`}>
        <span>{match.home}</span>
        <span className="value">{(match.home_win_prob * 100).toFixed(0)}%</span>
      </div>
      <div className="prob-bar">
        <div className="prob-bar-fill" style={{ width: `${match.home_win_prob * 100}%` }} />
      </div>
      <div className={`bracket-side ${!homeFavorite ? 'favorite' : ''}`}>
        <span>{match.away}</span>
        <span className="value">{(match.away_win_prob * 100).toFixed(0)}%</span>
      </div>
    </div>
  );
}

export default function BracketPage() {
  const [bracket, setBracket] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    getBracket()
      .then(setBracket)
      .catch((err) => setError(err.message));
  }, []);

  if (error) return <p className="state-message error">Couldn't load the bracket: {error}</p>;
  if (!bracket) return <p className="state-message">Loading bracket...</p>;

  const topOdds = bracket.champion_odds.slice(0, 10);
  const maxOdds = topOdds.length ? topOdds[0].probability : 1;

  return (
    <>
      <h1 className="page-title">Bracket</h1>
      <p className="page-subtitle">
        Real scores where the match has been played. Where it hasn't, percentages are the
        Poisson + Dixon-Coles model's win probability for that matchup.
      </p>

      <div className="bracket-columns">
        {bracket.rounds.map((round) => (
          <div key={round.name} className="bracket-column">
            <h3>{round.name}</h3>
            {round.matches.map((match, i) => (
              <BracketMatch key={i} match={match} />
            ))}
          </div>
        ))}
      </div>

      {topOdds.length > 0 && (
        <div className="champion-odds">
          <h3>Who wins the World Cup? (Monte Carlo, every path considered)</h3>
          {topOdds.map((row) => (
            <div key={row.team} className="odds-row">
              <span className="team-name">{row.team}</span>
              <div className="bar-track">
                <div className="bar-fill" style={{ width: `${(row.probability / maxOdds) * 100}%` }} />
              </div>
              <span className="pct">{(row.probability * 100).toFixed(1)}%</span>
            </div>
          ))}
        </div>
      )}

      <div className="card assumptions">
        <strong>How to read this</strong>
        <ul>
          {bracket.assumptions.map((note, i) => (
            <li key={i}>{note}</li>
          ))}
        </ul>
      </div>
    </>
  );
}
