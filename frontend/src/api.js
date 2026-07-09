async function getJSON(path) {
  const res = await fetch(path);
  if (!res.ok) {
    throw new Error(`${path} failed: ${res.status}`);
  }
  return res.json();
}

export function getStandings() {
  return getJSON('/api/standings');
}

export function getMatches() {
  return getJSON('/api/matches');
}

export function getBracket() {
  return getJSON('/api/bracket');
}

export function getTeams() {
  return getJSON('/api/teams');
}

export function getAnalysis() {
  return getJSON('/api/analysis');
}
