export const isMissing = (v) => v === null || v === undefined || v === "" || Number.isNaN(v);
export const show = (v, fallback = "–") => (isMissing(v) ? fallback : v);
export const money = (v, digits = 2) =>
  isMissing(v) ? "–" : `$${Number(v).toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits })}`;
export const pct = (v, digits = 1) => (isMissing(v) ? "–" : `${(Number(v) * 100).toFixed(digits)}%`);
export const int = (v) => (isMissing(v) ? "–" : Math.round(Number(v)).toLocaleString("en-US"));
export const cardText = (p) => [p.card4, p.card6].filter((x) => !isMissing(x)).join(" · ") || "–";
export const productText = (p) => [p.ProductCD, p.card6].filter((x) => !isMissing(x)).join(" · ") || "–";
