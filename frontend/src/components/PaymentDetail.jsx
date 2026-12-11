// The right-hand panel: score, badges, key facts and "why it was flagged".
import { KeyValues, Pill, Reasons } from "./ui.jsx";
import { cardText, int, isMissing, money, pct, show } from "../format.js";

export default function PaymentDetail({ p, reasonsTitle = "Why it was flagged", extra = false, showReasons = true }) {
  const ring = isMissing(p.ring_uids) || p.ring_uids <= 1 ? "Alone" : `${int(p.ring_uids)} customers`;
  const pairs = [
    ["Amount", money(p.TransactionAmt)], ["Expected loss", money(p.expected_loss)],
    ["Product", show(p.ProductCD)], ["Card", cardText(p)],
    ["Email domain", show(p.P_emaildomain)], ["Device", show(p.DeviceType)],
  ];
  if (extra) pairs.push(["Customer's earlier payments", int(p.uid_n_before ?? 0)],
    ["Known frauds on customer", int(p.uid_fraud_known ?? 0)], ["Ring", ring]);
  else pairs.push(["Ring", ring], ["Known frauds on customer", int(p.uid_fraud_known ?? 0)]);
  return (
    <>
      <div className="score" style={{ color: p.risk_band === "High" ? "var(--high)" : p.risk_band === "Medium" ? "var(--medium)" : "var(--ink)" }}>
        {pct(p.probability)}
      </div>
      <div className="tags">
        <Pill label={`${p.risk_band} risk`} tone={p.risk_band} />
        <Pill ghost label={p.decision} tone={p.decision} />
      </div>
      <KeyValues pairs={pairs} />
      {showReasons && <><div className="section-title">{reasonsTitle}</div><Reasons items={p.reasons} /></>}
    </>
  );
}
