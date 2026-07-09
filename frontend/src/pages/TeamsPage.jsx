import { useEffect, useState } from 'react';
import { getTeams } from '../api.js';

export default function TeamsPage() {
  const [teams, setTeams] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    getTeams()
      .then((data) => setTeams(data.teams))
      .catch((err) => setError(err.message));
  }, []);

  if (error) return <p className="state-message error">Couldn't load teams: {error}</p>;
  if (!teams) return <p className="state-message">Loading teams...</p>;

  return (
    <>
      <h1 className="page-title">Teams</h1>
      <p className="page-subtitle">
        All 48 teams, ranked by how far they've gone. Attack/defense ratings are each team's
        expected goals for/against versus an average opponent at a neutral venue, from the
        same Poisson model used everywhere else in PitchPredict.
      </p>
      <div className="card teams-table-wrap">
        <table className="teams-table">
          <thead>
            <tr>
              <th>Team</th>
              <th>Group</th>
              <th>Status</th>
              <th className="num">P</th>
              <th className="num">W</th>
              <th className="num">D</th>
              <th className="num">L</th>
              <th className="num">GD</th>
              <th className="num">Pts</th>
              <th className="num">Attack</th>
              <th className="num">Defense</th>
            </tr>
          </thead>
          <tbody>
            {teams.map((team) => (
              <tr key={team.team} className={team.eliminated ? 'eliminated' : ''}>
                <td>{team.team}</td>
                <td>{team.group}</td>
                <td>
                  <span className={`status-badge ${team.eliminated ? '' : 'alive'}`}>
                    {team.eliminated ? `Out - ${team.status}` : team.status}
                  </span>
                </td>
                <td className="num">{team.played}</td>
                <td className="num">{team.won}</td>
                <td className="num">{team.drawn}</td>
                <td className="num">{team.lost}</td>
                <td className="num">{team.goal_diff > 0 ? `+${team.goal_diff}` : team.goal_diff}</td>
                <td className="num">{team.points}</td>
                <td className="num">{team.attack_rating.toFixed(2)}</td>
                <td className="num">{team.defense_rating.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
