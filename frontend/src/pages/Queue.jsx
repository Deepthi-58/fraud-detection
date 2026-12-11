import { useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import { useApi } from "../useApi.js";
import Icon from "../components/Icon.jsx";
import PaymentDetail from "../components/PaymentDetail.jsx";
import { Card, Empty, ErrorBanner, Kpis, PageHeader, Pill, RiskBar, Segmented, Skeleton, Toast } from "../components/ui.jsx";
import { money, productText } from "../format.js";

const STRATEGIES = [["prob", "Probability"], ["loss", "Expected loss"], ["hybrid", "Hybrid"]];
const BUDGETS = [0.005, 0.01, 0.02, 0.05];
const verdictLabel = (v) => (v ? v[0].toUpperCase() + v.slice(1) : "Pending");

export default function Queue() {
  const days = useApi(() => api.days());
  const [day, setDay] = useState(null);
  const [budget, setBudget] = useState(0.01);
  const [mode, setMode] = useState("prob");
  const [selected, setSelected] = useState(null);
  const [toast, setToast] = useState("");
  const [saving, setSaving] = useState(false);
  const [reveal, setReveal] = useState(false);
  const panel = useRef(null);
  // on a phone the detail panel sits below the table: jump to it after a click
  const pick = (id) => {
    setSelected(id);
    if (window.innerWidth <= 1100) setTimeout(() => panel.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 50);
  };

  useEffect(() => { if (days.data?.length && day === null) setDay(days.data[days.data.length - 1]); }, [days.data, day]);
  const queue = useApi(() => (day === null ? Promise.resolve(null) : api.queue(day, budget, mode)), [day, budget, mode]);
  const rows = queue.data || [];
  const sel = rows.find((r) => r.TransactionID === selected) || rows[0];
  useEffect(() => setReveal(false), [sel?.TransactionID]);

  async function decide(verdict) {
    setSaving(true);
    try {
      await api.addFeedback(sel.TransactionID, verdict);
      setToast(`Payment ${sel.TransactionID} marked as ${verdict === "fraud" ? "fraud" : "legitimate"}`);
      queue.reload();
    } catch (e) { setToast(`Could not save: ${e.message}`); }
    setSaving(false);
  }

  const reviewed = rows.filter((r) => r.verdict).length;
  const confirmed = rows.filter((r) => r.verdict === "fraud").length;
  const expected = rows.reduce((s, r) => s + r.expected_loss, 0);

  return (
    <>
      <PageHeader title="Review queue" subtitle="Payments analysts should check today, best first.">
        {days.data && (
          <select className="select" value={day ?? ""} onChange={(e) => setDay(Number(e.target.value))} aria-label="Day">
            {days.data.map((d) => <option key={d} value={d}>Day {d}</option>)}
          </select>
        )}
        <select className="select" value={budget} onChange={(e) => setBudget(Number(e.target.value))} aria-label="Review budget">
          {BUDGETS.map((b) => <option key={b} value={b}>Budget {b * 100}%</option>)}
        </select>
        <Segmented options={STRATEGIES} value={mode} onChange={setMode} />
      </PageHeader>
      <ErrorBanner error={days.error || queue.error} />

      <Kpis items={[
        ["In queue", rows.length || "–", `${budget * 100}% of the day's payments`],
        ["Expected fraud loss", money(expected, 0), "probability × amount"],
        ["Reviewed", `${reviewed} / ${rows.length}`, rows.length ? `${Math.round((100 * reviewed) / rows.length)}% done` : ""],
        ["Confirmed fraud", confirmed, reviewed ? `${Math.round((100 * confirmed) / reviewed)}% of reviewed` : "no verdicts yet"],
      ]} />

      <div className="grid-main">
        <Card title="Queue" subtitle={`${rows.length} payments · click a row`} body={false}>
          {queue.loading && !rows.length ? <div className="card-body"><Skeleton height={320} /></div>
            : !rows.length ? <Empty>No payments in the queue for this day.</Empty> : (
              <div className="table-wrap table-scroll">
                <table>
                  <thead><tr><th>ID</th><th>Risk</th><th className="r">Amount</th><th className="r">Exp. loss</th>
                    <th>Product</th><th>Band</th><th>Verdict</th></tr></thead>
                  <tbody>
                    {rows.map((r) => (
                      <tr key={r.TransactionID} onClick={() => pick(r.TransactionID)}
                        className={`clickable${sel && r.TransactionID === sel.TransactionID ? " selected" : ""}`}>
                        <td>{r.TransactionID}</td>
                        <td><RiskBar p={r.probability} band={r.risk_band} /></td>
                        <td className="r">{money(r.TransactionAmt)}</td>
                        <td className="r">{money(r.expected_loss)}</td>
                        <td>{productText(r)}</td>
                        <td><Pill label={r.risk_band} tone={r.risk_band} /></td>
                        <td><Pill ghost label={verdictLabel(r.verdict)} tone={verdictLabel(r.verdict)} /></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
        </Card>

        {sel && (
          <div className="sticky-panel" ref={panel}>
          <Card title={`Payment ${sel.TransactionID}`} subtitle={`Day ${sel.day}`}>
            <PaymentDetail p={sel} />
            <div className="actions">
              <button className="btn primary" disabled={saving} onClick={() => decide("fraud")}><Icon name="flag" size={16} />Confirm fraud</button>
              <button className="btn" disabled={saving} onClick={() => decide("legit")}><Icon name="ok" size={16} />Mark legitimate</button>
            </div>
            <div className="reveal">
              {sel.verdict && <>Current verdict: <b>{verdictLabel(sel.verdict)}</b>. A new click replaces it. · </>}
              {reveal ? <>Real outcome: <b>{sel.isFraud === 1 ? "Fraud" : "Legitimate"}</b> (in real life known weeks later)</>
                : <button className="link-btn" onClick={() => setReveal(true)}>Reveal the real outcome (demo only)</button>}
            </div>
          </Card>
          </div>
        )}
      </div>
      <Toast message={toast} onDone={() => setToast("")} />
    </>
  );
}
