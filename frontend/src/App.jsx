import { useEffect, useState } from "react";
import { NavLink, Navigate, Route, Routes, useLocation } from "react-router-dom";
import Icon from "./components/Icon.jsx";
import { Pill } from "./components/ui.jsx";
import { api } from "./api.js";
import Overview from "./pages/Overview.jsx";
import Queue from "./pages/Queue.jsx";
import Lookup from "./pages/Lookup.jsx";
import Score from "./pages/Score.jsx";
import Performance from "./pages/Performance.jsx";
import Rings from "./pages/Rings.jsx";
import Settings from "./pages/Settings.jsx";

const NAV = [
  ["Monitor", [["/overview", "Overview", "grid"]]],
  ["Investigate", [["/queue", "Review queue", "check"], ["/lookup", "Payment lookup", "search"], ["/score", "Score a payment", "bolt"]]],
  ["Insights", [["/performance", "Model performance", "chart"], ["/rings", "Fraud rings", "hub"]]],
  ["System", [["/settings", "Settings & logs", "gear"]]],
];

function Brand() {
  return (
    <div className="brand">
      <div className="brand-mark"><Icon name="shield" size={18} /></div>
      <div><b>Fraud Ops</b><small>Analyst console</small></div>
    </div>
  );
}

export default function App() {
  const [open, setOpen] = useState(false);          // mobile menu
  const [online, setOnline] = useState(null);       // API status for the sidebar badge
  const [demoLabel, setDemoLabel] = useState("");   // e.g. "Synthetic demo data" on the public site
  const location = useLocation();

  useEffect(() => setOpen(false), [location.pathname]);
  useEffect(() => {
    const check = () => api.health().then(
      (h) => { setOnline(true); setDemoLabel(h?.demo_label || ""); },
      () => setOnline(false));
    check();
    const t = setInterval(check, 30000);
    return () => clearInterval(t);
  }, []);

  return (
    <div className="app">
      <header className="topbar">
        <Brand />
        <button className="menu-btn" onClick={() => setOpen((o) => !o)} aria-label="Menu"><Icon name={open ? "close" : "menu"} /></button>
      </header>
      <aside className={`sidebar${open ? " open" : ""}`}>
        <Brand />
        <nav>
          {NAV.map(([section, links]) => (
            <div key={section}>
              <div className="nav-section">{section}</div>
              {links.map(([to, label, icon]) => (
                <NavLink key={to} to={to} className={({ isActive }) => `nav-link${isActive ? " active" : ""}`}>
                  <Icon name={icon} />{label}
                </NavLink>
              ))}
            </div>
          ))}
        </nav>
        <div className="sidebar-foot">
          {online === null ? <Pill ghost label="Checking API…" tone="var(--muted)" />
            : <Pill ghost label={online ? "API connected" : "API offline"} tone={online ? "Low" : "High"} />}
          {demoLabel && <div style={{ marginTop: 8 }}><Pill ghost label={demoLabel} tone="Medium" /></div>}
        </div>
      </aside>
      <main className="main">
        <div className="container">
          <Routes>
            <Route path="/" element={<Navigate to="/overview" replace />} />
            <Route path="/overview" element={<Overview />} />
            <Route path="/queue" element={<Queue />} />
            <Route path="/lookup" element={<Lookup />} />
            <Route path="/lookup/:id" element={<Lookup />} />
            <Route path="/score" element={<Score />} />
            <Route path="/performance" element={<Performance />} />
            <Route path="/rings" element={<Rings />} />
            <Route path="/settings" element={<Settings />} />
            <Route path="*" element={<Navigate to="/overview" replace />} />
          </Routes>
        </div>
      </main>
    </div>
  );
}
