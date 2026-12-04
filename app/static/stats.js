import { api, h, ms, plural } from "./dom.js";

const STAGES = { total: "Full answer", generate: "Gemini writes the answer", embed: "Question turned into numbers", rerank: "Reranking", retrieve: "Searching", cache_lookup: "Checking memory" };
const COUNTS = [["questions", "asked in total"], ["cache_hits", "answered from memory"], ["refused", "not in the docs, so refused"], ["saved_answers", "saved answers shown"], ["rate_limited", "slowed down for asking too fast"], ["errors", "failed"]];

export function showStats(root) {
  const body = h("div", {}, h("p", { className: "quiet" }, "Loading…"));
  root.replaceChildren(h("h1", {}, "Live stats"), body);
  const refresh = () => document.hidden || api("/stats").then((s) => draw(body, s)).catch((e) => {
    body.replaceChildren(h("p", { className: "status error" }, e.message));
  });
  refresh();
  const timer = setInterval(refresh, 10_000);
  return () => clearInterval(timer);
}

function draw(body, s) {
  const since = new Date(s.started_at).toLocaleString("en-GB", { day: "numeric", month: "long", hour: "2-digit", minute: "2-digit" });
  const stages = Object.keys(STAGES).filter((k) => s.latency_ms[k]);
  const longest = Math.max(...stages.map((k) => s.latency_ms[k].p95));
  body.replaceChildren(
    h("p", { className: "lead" }, `Since the server started on ${since}. Updates every 10 seconds.`),
    h("dl", { className: "counts" }, COUNTS.map(([key, label]) => h("div", {}, h("dt", {}, label), h("dd", {}, s[key].toLocaleString("en"))))),
    h("h2", {}, "How long each step takes"),
    stages.length ? h("div", { className: "scroll" }, h("table", { className: "latency" },
      h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Step"), h("th", { scope: "col" }, "Typical"), h("th", { scope: "col" }, "95% finish within"), h("td"))),
      h("tbody", {}, stages.map((k) => {
        const t = s.latency_ms[k];
        return h("tr", {}, h("th", { scope: "row" }, STAGES[k], h("small", {}, plural(t.requests, "request"))), h("td", {}, ms(t.p50)), h("td", {}, ms(t.p95)),
          h("td", { className: "track-cell" }, h("span", { className: "track" }, h("i", { vars: { "--value": t.p50 / longest } }))));
      }))))
      : h("p", {}, "Nothing to show yet. ", h("a", { href: "#ask" }, "Ask a question"), " and its timings appear here."));
}
