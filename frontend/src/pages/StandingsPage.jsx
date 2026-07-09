import { useEffect, useState } from 'react';
import { getStandings } from '../api.js';

export default function StandingsPage() {
  const [groups, setGroups] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    getStandings()
      .then((data) => setGroups(data.groups))
      .catch((err) => setError(err.message));
  }, []);

  if (error) return <p className="state-message error">Couldn't load standings: {error}</p>;
  if (!groups) return <p className="state-message">Loading standings...</p>;

  return (
    <>
      <h1 className="page-title">Standings</h1>
      <p className="page-subtitle">
        Group stage results for the 2026 World Cup. Top two of each group qualify directly for
        the knockout rounds; the best eight third-place teams join them.
      </p>
      <div className="standings-grid">
        {groups.map((group) => (
          <div key={group.label} className="card group-card">
            <h3>Group {group.label}</h3>
            <table className="standings-table">
              <thead>
                <tr>
                  <th>Team</th>
                  <th className="num">P</th>
                  <th className="num">W</th>
                  <th className="num">D</th>
                  <th className="num">L</th>
                  <th className="num">GD</th>
                  <th className="num">Pts</th>
                </tr>
              </thead>
              <tbody>
                {group.teams.map((team, i) => (
                  <tr key={team.team} className={i < 2 ? 'qualifies' : ''}>
                    <td>{team.team}</td>
                    <td className="num">{team.played}</td>
                    <td className="num">{team.won}</td>
                    <td className="num">{team.drawn}</td>
                    <td className="num">{team.lost}</td>
                    <td className="num">{team.goal_diff > 0 ? `+${team.goal_diff}` : team.goal_diff}</td>
                    <td className="num">{team.points}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ))}
      </div>
    </>
  );
}
