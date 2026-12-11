import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../api.js";
import { useApi } from "../useApi.js";
import BarChart from "../components/BarChart.jsx";
import Icon from "../components/Icon.jsx";
import { Card, ErrorBanner, Kpis, PageHeader, Skeleton } from "../components/ui.jsx";
import { int, money, pct } from "../format.js";

export default function Overview() {
  const navigate = useNavigate();
  const { data, loading, error } = useApi(() => api.summary());
  const [day, setDay] = useState(null);
  useEffect(() => { if (data?.length && day === null) setDay(data[data.length - 1].day); }, [data, day]);

  const row = data?.find((d) => d.day === day);
  return (
    <>
      <PageHeader title="Overview" subtitle="Daily risk across the most recent payments.">
        {data && (
          <select className="select" value={day ?? ""} onChange={(e) => setDay(Number(e.target.value))} aria-label="Day">
            {data.map((d) => <option key={d.day} value={d.day}>Day {d.day}</option>)}
          </select>
        )}
        <button className="btn primary" onClick={() => navigate("/queue")}>Open review queue <Icon name="arrow" size={16} /></button>
      </PageHeader>
      <ErrorBanner error={error} />
      {loading && <Skeleton height={110} />}
      {row && (
        <>
          <Kpis items={[
            ["Payments", int(row.payments), `${money(row["volume_$"], 0)} total volume`],
            ["Alerts to review", int(row.alerts), `${pct(row.alerts / row.payments)} of payments (cost rule)`],
            ["Expected fraud loss", money(row["expected_fraud_$"], 0), "sum of probability × amount"],
            ["High-risk payments", int(row.high_risk), "probability ≥ 50%"],
          ]} />
          <div className="grid-2">
            <Card title="Alerts per day" subtitle="Sent to review by the expected-cost rule">
              <BarChart data={data} x="day" y="alerts" highlight={day} xLabel="Day" />
            </Card>
            <Card title="Expected fraud loss per day" subtitle="Sum of probability × amount">
              <BarChart data={data} x="day" y="expected_fraud_$" highlight={day} xLabel="Day" format={(v) => money(v, 0)} />
            </Card>
          </div>
          <Card title="Daily summary" subtitle="Actual frauds are only known weeks later; shown because this is historical data" body={false}>
            <div className="table-wrap">
              <table>
                <thead><tr><th>Day</th><th className="r">Payments</th><th className="r">Volume</th><th className="r">Alerts</th>
                  <th className="r">High risk</th><th className="r">Expected loss</th><th className="r">Actual frauds</th></tr></thead>
                <tbody>
                  {[...data].reverse().map((d) => (
                    <tr key={d.day} className={`clickable${d.day === day ? " selected" : ""}`} onClick={() => setDay(d.day)}>
                      <td>Day {d.day}</td><td className="r">{int(d.payments)}</td><td className="r">{money(d["volume_$"], 0)}</td>
                      <td className="r">{int(d.alerts)}</td><td className="r">{int(d.high_risk)}</td>
                      <td className="r">{money(d["expected_fraud_$"], 0)}</td><td className="r">{int(d.actual_frauds)}</td>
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
