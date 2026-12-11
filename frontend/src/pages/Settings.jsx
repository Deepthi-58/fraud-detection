import { api } from "../api.js";
import { useApi } from "../useApi.js";
import Icon from "../components/Icon.jsx";
import { Card, Empty, ErrorBanner, KeyValues, PageHeader, Pill } from "../components/ui.jsx";

function downloadCsv(rows) {
  const cols = ["timestamp", "TransactionID", "verdict", "analyst", "note"];
  const csv = [cols.join(","), ...rows.map((r) => cols.map((c) => JSON.stringify(r[c] ?? "")).join(","))].join("\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  const a = Object.assign(document.createElement("a"), { href: url, download: "feedback.csv" });
  a.click();
  URL.revokeObjectURL(url);
}

export default function Settings() {
  const health = useApi(() => api.health());
  const model = useApi(() => api.model());
  const fb = useApi(() => api.feedback());
  const rows = [...(fb.data || [])].reverse();
  return (
    <>
      <PageHeader title="Settings & logs" subtitle="Connection, model details and the analyst feedback log." />
      <ErrorBanner error={health.error && !health.loading ? health.error : null} />
      <div className="grid-2">
        <Card title="Scoring service" right={<button className="btn" style={{ height: 32 }} onClick={() => { health.reload(); fb.reload(); }}><Icon name="refresh" size={15} />Refresh</button>}>
          <Pill ghost label={health.data ? "API connected" : health.loading ? "Checking…" : "API offline"} tone={health.data ? "Low" : health.loading ? "var(--muted)" : "High"} />
          <div style={{ height: 12 }} />
          <KeyValues pairs={[["API address", "/api (same server)"], ["Demo payments", health.data ? health.data.demo_payments.toLocaleString() : "–"]]} />
          <p className="hint" style={{ marginTop: 12 }}>Interactive API documentation: <a className="link-btn" href="/docs" target="_blank" rel="noreferrer">/docs</a></p>
        </Card>
        <Card title="Model">
          {model.data && <KeyValues pairs={[["Version", model.data.version], ["Trained", model.data.trained_at.replace("T", " ").slice(0, 16)],
            ["Features", model.data.n_features], ["Test PR-AUC", model.data.test_metrics["PR-AUC"].toFixed(3)]]} />}
        </Card>
      </div>
      <Card title="Analyst feedback log" right={rows.length ? <button className="btn" style={{ height: 32 }} onClick={() => downloadCsv(rows)}><Icon name="download" size={15} />Download CSV</button> : null} body={false}>
        {!rows.length ? <Empty>No verdicts yet. Confirm or clear payments in the review queue.</Empty> : (
          <div className="table-wrap">
            <table>
              <thead><tr><th>Time (UTC)</th><th>Transaction</th><th>Verdict</th><th>Analyst</th></tr></thead>
              <tbody>{rows.map((r, i) => (
                <tr key={i}><td>{r.timestamp.replace("T", " ").slice(0, 19)}</td><td>{r.TransactionID}</td>
                  <td><Pill ghost label={r.verdict === "fraud" ? "Fraud" : "Legit"} tone={r.verdict === "fraud" ? "Fraud" : "Legit"} /></td><td>{r.analyst}</td></tr>
              ))}</tbody>
            </table>
          </div>
        )}
      </Card>
    </>
  );
}
