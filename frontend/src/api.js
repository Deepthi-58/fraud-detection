// Every call to the FastAPI back end goes through this file.
// "/api" is forwarded to FastAPI by Vite in development, and served by FastAPI itself in production.
const BASE = import.meta.env.VITE_API_URL || "/api";

async function request(path, options = {}) {
  const res = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch { /* keep statusText */ }
    const err = new Error(detail);
    err.status = res.status;
    throw err;
  }
  return res.json();
}

export const api = {
  health: () => request("/health"),
  model: () => request("/model"),
  days: () => request("/days").then((r) => r.days),
  summary: () => request("/summary"),
  queue: (day, budget, mode) => request(`/queue?day=${day}&budget=${budget}&mode=${mode}`),
  payment: (id) => request(`/payments/${id}`),
  rings: (limit = 50) => request(`/rings?limit=${limit}`),
  results: () => request("/results"),
  score: (payments) => request("/score", { method: "POST", body: JSON.stringify({ payments }) }),
  feedback: () => request("/feedback"),
  addFeedback: (transaction_id, verdict) =>
    request("/feedback", { method: "POST", body: JSON.stringify({ transaction_id, verdict }) }),
};
