import { useEffect, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { api } from "../api.js";
import Icon from "../components/Icon.jsx";
import PaymentDetail from "../components/PaymentDetail.jsx";
import { Card, Empty, ErrorBanner, PageHeader, Pill, Reasons, RiskBar, Skeleton } from "../components/ui.jsx";
import { money, productText } from "../format.js";

export default function Lookup() {
  const { id } = useParams();
  const navigate = useNavigate();
  const [text, setText] = useState(id || "");
  const [state, setState] = useState({ data: null, loading: false, error: null, notFound: false });

  useEffect(() => {
    setText(id || "");
    if (!id) return setState({ data: null, loading: false, error: null, notFound: false });
    setState({ data: null, loading: true, error: null, notFound: false });
    api.payment(id).then(
      (data) => setState({ data, loading: false, error: null, notFound: false }),
      (error) => setState({ data: null, loading: false, error: error.status === 404 ? null : error, notFound: error.status === 404 })
    );
  }, [id]);

  const submit = (e) => { e.preventDefault(); const v = text.trim(); if (/^\d+$/.test(v)) navigate(`/lookup/${v}`); };
  const p = state.data?.payment;
  const related = state.data?.related || [];

  return (
    <>
      <PageHeader title="Payment lookup" subtitle="Everything about one payment, its customer and its ring." />
      <Card>
        <form onSubmit={submit} style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
          <input className="input" style={{ flex: "1 1 260px" }} value={text} onChange={(e) => setText(e.target.value)}
            placeholder="Transaction ID, e.g. from the review queue" inputMode="numeric" aria-label="Transaction ID" />
          <button className="btn primary" type="submit"><Icon name="search" size={16} />Look up</button>
        </form>
      </Card>
      <div style={{ height: 14 }} />
      <ErrorBanner error={state.error} />
      {state.loading && <Skeleton height={280} />}
      {state.notFound && <div className="banner info">No payment with ID {id} in the demo data.</div>}
      {!id && <Empty>Enter a transaction ID to see its risk, reasons and related payments.</Empty>}
      {p && (
        <>
          <div className="grid-main">
            <Card title={`Payment ${p.TransactionID}`} subtitle={`Day ${p.day}`}>
              <PaymentDetail p={p} extra showReasons={false} />
            </Card>
            <Card title="Why the model scored it this way" subtitle="Top factors pushing towards fraud">
              <Reasons items={p.reasons} />
            </Card>
          </div>
          <Card title="Related payments" subtitle="Same customer or same device ring · click to open" body={false}>
            {!related.length ? <Empty>No related payments in the demo period.</Empty> : (
              <div className="table-wrap">
                <table>
                  <thead><tr><th>ID</th><th>Day</th><th>Risk</th><th className="r">Amount</th><th>Product</th><th>Band</th><th>Decision</th></tr></thead>
                  <tbody>
                    {related.map((r) => (
                      <tr key={r.TransactionID} className="clickable" onClick={() => navigate(`/lookup/${r.TransactionID}`)}>
                        <td>{r.TransactionID}</td><td>Day {r.day}</td><td><RiskBar p={r.probability} band={r.risk_band} /></td>
                        <td className="r">{money(r.TransactionAmt)}</td><td>{productText(r)}</td>
                        <td><Pill label={r.risk_band} tone={r.risk_band} /></td><td><Pill ghost label={r.decision} tone={r.decision} /></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Card>
        </>
      )}
    </>
  );
}
