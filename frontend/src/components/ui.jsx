// Reusable building blocks. Every page is made of these, so they all look the same.
import { useEffect } from "react";
import Icon from "./Icon.jsx";
import { pct } from "../format.js";

export const COLORS = { High: "var(--high)", Medium: "var(--medium)", Low: "var(--low)",
  Fraud: "var(--high)", Legit: "var(--low)", Pending: "var(--muted)", Review: "var(--accent)", Approve: "#98a2b3" };

export function PageHeader({ title, subtitle, children }) {
  return (
    <div className="page-head">
      <div><h1>{title}</h1>{subtitle && <p>{subtitle}</p>}</div>
      {children && <div className="controls">{children}</div>}
    </div>
  );
}

// status pill = coloured dot + text label (never colour alone)
export function Pill({ label, tone, ghost = false }) {
  return <span className={`pill${ghost ? " ghost" : ""}`}><i style={{ background: COLORS[tone] || tone || "var(--muted)" }} />{label}</span>;
}

export function Kpis({ items, three = false }) {
  return (
    <div className={`kpis${three ? " three" : ""}`}>
      {items.map(([label, value, hint]) => (
        <div className="kpi" key={label}><small>{label}</small><b>{value}</b><span>{hint}</span></div>
      ))}
    </div>
  );
}

export function Card({ title, subtitle, children, body = true, right }) {
  return (
    <section className="card">
      {title && <div className="card-head"><b>{title}</b>{right || (subtitle && <span>{subtitle}</span>)}</div>}
      {body ? <div className="card-body">{children}</div> : children}
    </section>
  );
}

export function RiskBar({ p, band }) {
  return (
    <div className="risk">
      <div className="risk-bar"><span style={{ width: `${Math.round(p * 100)}%`, background: COLORS[band] }} /></div>
      <b>{pct(p, 0)}</b>
    </div>
  );
}

export function Reasons({ items }) {
  if (!items || items.length === 0) return <div className="empty" style={{ padding: 20 }}>No strong fraud signals for this payment.</div>;
  const top = Math.max(...items.map((r) => r.impact)) || 1;
  return items.map((r) => (
    <div className="reason" key={r.feature} title={`impact +${r.impact.toFixed(2)}`}>
      <span>{r.text}</span>
      <div className="impact"><span style={{ width: `${(100 * r.impact) / top}%` }} /></div>
    </div>
  ));
}

export function KeyValues({ pairs }) {
  return <div className="kv">{pairs.map(([k, v]) => <div key={k}><small>{k}</small><b>{v}</b></div>)}</div>;
}

export function Segmented({ options, value, onChange }) {
  return (
    <div className="segmented" role="radiogroup">
      {options.map(([key, label]) => (
        <button key={key} type="button" role="radio" aria-checked={value === key}
          className={value === key ? "on" : ""} onClick={() => onChange(key)}>{label}</button>
      ))}
    </div>
  );
}

export function Empty({ children }) { return <div className="empty">{children}</div>; }

export function Skeleton({ height = 120 }) { return <div className="skeleton" style={{ height }} />; }

export function ErrorBanner({ error }) {
  if (!error) return null;
  const offline = !error.status || error.status >= 500;  // no answer, or the dev proxy could not reach FastAPI
  return (
    <div className="banner">
      <Icon name="flag" />
      <div>
        <b>{offline ? "Can't reach the API." : "Something went wrong."}</b>{" "}
        {offline ? "Start it in a terminal with  uvicorn api.main:app --reload  and refresh this page." : error.message}
      </div>
    </div>
  );
}

export function Toast({ message, onDone }) {
  useEffect(() => {
    if (!message) return;
    const t = setTimeout(onDone, 2600);
    return () => clearTimeout(t);
  }, [message, onDone]);
  if (!message) return null;
  return <div className="toast" role="status"><Icon name="ok" />{message}</div>;
}
