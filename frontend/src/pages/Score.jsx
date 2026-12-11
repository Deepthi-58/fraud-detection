import { useState } from "react";
import { api } from "../api.js";
import Icon from "../components/Icon.jsx";
import { Card, Empty, ErrorBanner, KeyValues, PageHeader, Pill, Reasons } from "../components/ui.jsx";
import { money, pct } from "../format.js";

const PRODUCTS = ["W", "C", "R", "H", "S"];
const NETWORKS = ["visa", "mastercard", "american express", "discover"];
const EMAILS = ["gmail.com", "yahoo.com", "hotmail.com", "anonymous.com", "aol.com", "outlook.com", "icloud.com"];

const START = { base: "", amount: 120, product: "W", network: "visa", cardType: "debit", device: "", email: "gmail.com",
  uidRate: 0, cardRate: 0, shared: 0 };

export default function Score() {
  const [f, setF] = useState(START);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const set = (k) => (e) => setF({ ...f, [k]: e.target.type === "range" || e.target.type === "number" ? Number(e.target.value) : e.target.value });

  async function submit(e) {
    e.preventDefault();
    setBusy(true); setError(null); setNote("");
    try {
      let payment = {};
      if (f.base.trim()) {
        try {
          const found = await api.payment(f.base.trim());
          const { reasons, ...rest } = found.payment;
          payment = rest;
        } catch { setNote(`No payment ${f.base.trim()} in the demo data, so only your fields were used.`); }
      }
      Object.assign(payment, {
        TransactionAmt: f.amount, ProductCD: f.product, card4: f.network, card6: f.cardType,
        DeviceType: f.device || null, has_identity: f.device ? 1 : 0, P_emaildomain: f.email || null,
      });
      if (f.uidRate) payment.uid_fraud_rate = f.uidRate / 100;
      if (f.cardRate) payment.card_fraud_rate = f.cardRate / 100;
      if (f.shared) payment.device_uids_before = f.shared;
      const [res] = await api.score([payment]);
      setResult({ ...res, amount: f.amount });
    } catch (err) { setError(err); }
    setBusy(false);
  }

  return (
    <>
      <PageHeader title="Score a payment" subtitle="Check a single payment before it is approved." />
      <ErrorBanner error={error} />
      <div className="grid-2" style={{ alignItems: "start" }}>
        <Card title="Payment details" subtitle="Empty fields are treated as unknown">
          <form onSubmit={submit} className="form-grid">
            <div className="field full">
              <label htmlFor="base">Start from an existing payment (optional)</label>
              <input id="base" className="input" value={f.base} onChange={set("base")} placeholder="Transaction ID" inputMode="numeric" />
              <span className="hint">Copies that payment's history and network features, then applies the fields below.</span>
            </div>
            <div className="field full">
              <label htmlFor="amount">Amount (USD)</label>
              <input id="amount" className="input" type="number" min="0.01" step="0.01" value={f.amount} onChange={set("amount")} required />
            </div>
            <div className="field"><label htmlFor="product">Product code</label>
              <select id="product" className="select" value={f.product} onChange={set("product")}>{PRODUCTS.map((x) => <option key={x}>{x}</option>)}</select></div>
            <div className="field"><label htmlFor="network">Card network</label>
              <select id="network" className="select" value={f.network} onChange={set("network")}>{NETWORKS.map((x) => <option key={x}>{x}</option>)}</select></div>
            <div className="field"><label htmlFor="cardType">Card type</label>
              <select id="cardType" className="select" value={f.cardType} onChange={set("cardType")}><option>debit</option><option>credit</option></select></div>
            <div className="field"><label htmlFor="device">Device type</label>
              <select id="device" className="select" value={f.device} onChange={set("device")}>
                <option value="">Unknown</option><option value="desktop">desktop</option><option value="mobile">mobile</option></select></div>
            <div className="field full"><label htmlFor="email">Purchaser email domain</label>
              <select id="email" className="select" value={f.email} onChange={set("email")}>
                {EMAILS.map((x) => <option key={x}>{x}</option>)}<option value="">Other / unknown</option></select></div>
            <details className="more full">
              <summary>Network signals (optional)</summary>
              <div className="form-grid">
                <div className="field full"><label htmlFor="uidRate">Customer's known fraud rate: <b>{f.uidRate}%</b></label>
                  <input id="uidRate" className="range" type="range" min="0" max="100" value={f.uidRate} onChange={set("uidRate")} /></div>
                <div className="field full"><label htmlFor="cardRate">Card details' known fraud rate: <b>{f.cardRate}%</b></label>
                  <input id="cardRate" className="range" type="range" min="0" max="100" value={f.cardRate} onChange={set("cardRate")} /></div>
                <div className="field full"><label htmlFor="shared">Other customers on the same device</label>
                  <input id="shared" className="input" type="number" min="0" step="1" value={f.shared} onChange={set("shared")} /></div>
              </div>
            </details>
            <div className="full" style={{ display: "flex", gap: 10 }}>
              <button className="btn primary" style={{ flex: 1 }} type="submit" disabled={busy}><Icon name="bolt" size={16} />{busy ? "Scoring…" : "Score payment"}</button>
              <button className="btn" type="button" onClick={() => { setF(START); setResult(null); setNote(""); }}>Reset</button>
            </div>
          </form>
        </Card>

        <Card title="Result" subtitle={result ? "Scored just now" : ""}>
          {note && <div className="banner info">{note}</div>}
          {!result ? <Empty>Fill in the payment and press “Score payment”.</Empty> : (
            <>
              <div className="score" style={{ color: result.risk_band === "High" ? "var(--high)" : result.risk_band === "Medium" ? "var(--medium)" : "var(--ink)" }}>{pct(result.probability)}</div>
              <div className="tags"><Pill label={`${result.risk_band} risk`} tone={result.risk_band} /><Pill ghost label={result.decision} tone={result.decision} /></div>
              <KeyValues pairs={[["Amount", money(result.amount)], ["Expected loss", money(result.expected_loss)],
                ["Decision rule", "Review if expected loss > review cost"], ["Fraud probability", pct(result.probability, 2)]]} />
              <div className="section-title">Main risk factors</div>
              <Reasons items={result.reasons} />
            </>
          )}
        </Card>
      </div>
    </>
  );
}
