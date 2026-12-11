import { api } from "../api.js";
import { useApi } from "../useApi.js";
import { Card, ErrorBanner, KeyValues, Kpis, PageHeader, Skeleton } from "../components/ui.jsx";
import { money, pct } from "../format.js";

function ResultTable({ rows, first }) {
  const cols = Object.keys(rows[0]);
  const fmt = (v) => (typeof v === "number" ? (Math.abs(v) <= 1 ? v.toFixed(3) : v.toFixed(2)) : v);
  return (
    <div className="table-wrap">
      <table>
        <thead><tr>{cols.map((c) => <th key={c} className={c === first ? "" : "r"}>{c.replaceAll("_", " ")}</th>)}</tr></thead>
        <tbody>{rows.map((r, i) => <tr key={i}>{cols.map((c) => <td key={c} className={c === first ? "" : "r"}>{fmt(r[c])}</td>)}</tr>)}</tbody>
      </table>
    </div>
  );
}

export default function Performance() {
  const model = useApi(() => api.model());
  const results = useApi(() => api.results());
  const m = model.data?.test_metrics;
  const info = model.data;
  return (
    <>
      <PageHeader title="Model performance" subtitle="How well the model did on payments it never saw." />
      <ErrorBanner error={model.error} />
      {model.loading && <Skeleton height={110} />}
      {m && (
        <>
          <Kpis items={[
            ["PR-AUC", m["PR-AUC"].toFixed(3), "ranking quality; random ≈ 0.035"],
            ["Precision in top 1%", pct(m["precision@1%"]), "share of top-1% alerts that are fraud"],
            ["Fraud caught at 1% reviews", pct(m["recall@1%"]), `fraud dollars: ${pct(m["money@1%"])}`],
            ["Fraud caught at 5% reviews", pct(m["recall@5%"]), `fraud dollars: ${pct(m["money@5%"])}`],
          ]} />
          <div className="grid-2">
            <Card title="About this model">
              <KeyValues pairs={[["Version", info.version], ["Trained", info.trained_at.slice(0, 10)],
                ["Training days", `${info.train_days[0]}–${info.train_days[1]}`], ["Test days", `${info.test_days[0]}–${info.test_days[1]}`],
                ["Features", info.n_features], ["Algorithm", "LightGBM + graph features"]]} />
              <p className="hint" style={{ marginTop: 12 }}>Time-based split: trained on the past, tested on later weeks, as it would be used in production.</p>
            </Card>
            <Card title="Decision costs" subtitle="Assumptions used by the review rule">
              <KeyValues pairs={[["Analyst review", money(info.costs.review)], ["Good customer flagged", money(info.costs.friction)],
                ["Chargeback fee", money(info.costs.chargeback)], ["Rule", "Review if expected loss > cost"]]} />
              <p className="hint" style={{ marginTop: 12 }}>Review when p × (amount + chargeback fee) &gt; review cost + (1 − p) × friction.</p>
            </Card>
          </div>
        </>
      )}
      {results.data?.graph_comparison && (
        <div style={{ marginBottom: 14 }}>
          <Card title="Graph features: static test" subtitle="Day 9 · same split, same algorithm" body={false}>
            <ResultTable rows={results.data.graph_comparison} first="model" />
          </Card>
        </div>
      )}
      {results.data?.final_system && (
        <Card title="In operation: 4-month simulation" subtitle="Day 10 · 1% review budget, 14-day chargeback delay" body={false}>
          <ResultTable rows={results.data.final_system} first="experiment" />
        </Card>
      )}
      {results.data && !results.data.graph_comparison && !results.data.final_system && (
        <div className="banner info">The Day 9 and Day 10 tables appear here when results/day9_graph_comparison.csv and results/day10_final_system.csv exist.</div>
      )}
    </>
  );
}
