import { api } from "../api.js";
import { useApi } from "../useApi.js";
import { Card, Empty, ErrorBanner, Kpis, PageHeader, RiskBar, Skeleton } from "../components/ui.jsx";
import { int, money } from "../format.js";

const band = (p) => (p >= 0.5 ? "High" : p >= 0.1 ? "Medium" : "Low");

export default function Rings() {
  const { data, loading, error } = useApi(() => api.rings(50));
  const rows = data || [];
  return (
    <>
      <PageHeader title="Fraud rings" subtitle="Groups of customers linked by the same device fingerprint." />
      <ErrorBanner error={error} />
      {loading && <Skeleton height={110} />}
      {data && !rows.length && <Empty>No device-linked rings with more than one customer in the demo period.</Empty>}
      {rows.length > 0 && (
        <>
          <Kpis three items={[
            ["Rings shown", int(rows.length), "riskiest first"],
            ["Customers in these rings", int(rows.reduce((s, r) => s + r.customers, 0)), "linked through shared devices"],
            ["Alerts in these rings", int(rows.reduce((s, r) => s + r.alerts, 0)), "payments sent to review"],
          ]} />
          <Card title="Riskiest rings" subtitle="Ring IDs use the whole period: an investigation view, not a model input" body={false}>
            <div className="table-wrap">
              <table>
                <thead><tr><th>Ring</th><th className="r">Customers</th><th className="r">Payments</th><th>Avg risk</th>
                  <th className="r">Alerts</th><th className="r">Known frauds</th><th className="r">Volume</th></tr></thead>
                <tbody>
                  {rows.map((r) => (
                    <tr key={r.ring_id}>
                      <td>#{r.ring_id}</td><td className="r">{int(r.customers)}</td><td className="r">{int(r.payments)}</td>
                      <td><RiskBar p={r.mean_probability} band={band(r.mean_probability)} /></td>
                      <td className="r">{int(r.alerts)}</td><td className="r">{int(r.known_frauds_max)}</td><td className="r">{money(r["volume_$"], 0)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </>
      )}
    </>
  );
}
