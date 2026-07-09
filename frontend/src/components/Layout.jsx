const NAV_ITEMS = [
  { key: 'standings', label: 'Standings' },
  { key: 'bracket', label: 'Bracket' },
  { key: 'matches', label: 'Matches' },
  { key: 'teams', label: 'Teams' },
  { key: 'analysis', label: 'Analysis' },
];

export default function Layout({ activePage, onNavigate, children }) {
  return (
    <div className="app-shell">
      <header className="top-nav">
        <div className="brand">PitchPredict</div>
        <nav className="nav-links">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.key}
              type="button"
              className={item.key === activePage ? 'active' : ''}
              disabled={item.disabled}
              onClick={() => !item.disabled && onNavigate(item.key)}
              title={item.disabled ? 'Coming soon' : undefined}
            >
              {item.label}
            </button>
          ))}
        </nav>
      </header>
      <main>{children}</main>
    </div>
  );
}
