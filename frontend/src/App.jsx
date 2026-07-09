import { useState } from 'react';
import Layout from './components/Layout.jsx';
import StandingsPage from './pages/StandingsPage.jsx';
import MatchesPage from './pages/MatchesPage.jsx';
import BracketPage from './pages/BracketPage.jsx';
import TeamsPage from './pages/TeamsPage.jsx';
import AnalysisPage from './pages/AnalysisPage.jsx';

const PAGES = {
  standings: StandingsPage,
  matches: MatchesPage,
  bracket: BracketPage,
  teams: TeamsPage,
  analysis: AnalysisPage,
};

function App() {
  const [activePage, setActivePage] = useState('bracket');
  const ActivePage = PAGES[activePage];

  return (
    <Layout activePage={activePage} onNavigate={setActivePage}>
      <ActivePage />
    </Layout>
  );
}

export default App;
