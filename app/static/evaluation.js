import { api, day, h, markdown, ms, plural, tip } from "./dom.js";

const MODES = { dense: "Meaning", hybrid: "Meaning + keywords", hybrid_rerank: "Both, then rerank" };
const MEASURES = [
  ["doc_recall@5", "Right page among the first 5 results"],
  ["section_recall@5", "Right section among the first 5"],
  ["section_recall@1", "Right section in first place"],
  ["faithfulness", "Claims backed by the sources"],
];
const FACTS = [
  ["Claims backed by the sources", (s) => s.claims_supported.replace("/", " of ")],
  ["Trick questions refused", (s) => s.correctly_refused.replace("/", " of ")],
  ["95% of searches finish within", (s) => ms(s.p95_search_ms)],
  ["Typical time to a full answer", (s) => ms(s.p50_total_ms)],
  ["Text sent to Gemini, in tokens", (s) => `about ${Math.round(s.context_tokens)}`],
];
const percent = (x) => `${Math.round(x * 100)}%`;
let loaded = false;

export function showEvaluation(root) {
  if (loaded) return;
  root.replaceChildren(h("h1", {}, "How well does it work?"), h("p", { className: "lead" }, "Loading the latest results…"));
  api("/eval/latest").then((report) => { draw(root, report); loaded = true; }).catch((e) => {
    root.replaceChildren(h("h1", {}, "How well does it work?"), h("p", { className: "status error" }, e.message));
  });
}

function draw(root, { summary, rows, created_at, git_commit, settings }) {
  const modes = Object.keys(MODES).filter((m) => summary[m]);
  const claims = modes.map((m) => summary[m].claims_supported.split("/").map(Number));
  const [good, all] = [0, 1].map((i) => claims.reduce((sum, c) => sum + c[i], 0));
  const questions = rows.filter((r) => r.mode === modes[0]);

  const chart = h("div", { className: "chart" },
    h("ul", { className: "legend" }, modes.map((m) => h("li", {}, h("i", { className: m }), MODES[m]))),
    MEASURES.map(([key, title]) => h("section", {}, h("h3", {}, title), modes.map((m) =>
      tip(h("div", { className: "row", tabIndex: 0 }, h("span", { className: "track" }, h("i", { className: m, vars: { "--value": summary[m][key] } })), h("b", {}, percent(summary[m][key]))),
        percent(summary[m][key]), MODES[m])))));

  const table = h("div", { className: "scroll" }, h("table", {},
    h("thead", {}, h("tr", {}, h("td"), modes.map((m) => h("th", { scope: "col" }, MODES[m])))),
    h("tbody", {}, FACTS.map(([label, value]) => h("tr", {}, h("th", { scope: "row" }, label), modes.map((m) => h("td", {}, value(summary[m]))))))));

  const exam = h("div", { className: "exam" });
  const pick = h("select", { id: "exam-mode", onchange: () => exam.replaceChildren(...rows.filter((r) => r.mode === pick.value).map(row)) },
    modes.map((m) => h("option", { value: m, selected: m === "hybrid" }, MODES[m])));
  pick.dispatchEvent(new Event("change"));

  root.replaceChildren(
    h("h1", {}, "How well does it work?"),
    h("p", { className: "lead" }, `${good} of ${all} claims in its answers were backed by the documents. The exam has ${plural(questions.length, "question")}, written and frozen before any search code existed, and ${questions.filter((q) => !q.gold).length} of them can’t be answered from the docs on purpose.`),
    chart, table,
    h("div", { className: "prose quiet" },
      h("p", {}, "Adding keyword search didn’t beat meaning search on these 10 pages, and reranking made the order worse, so reranking is off by default. With so few questions, one question is worth about 7 points: small gaps are noise."),
      h("p", {}, `Run on ${day(created_at)}, code version ${git_commit.slice(0, 7)}. Gemini (${settings.gen_model}) wrote the answers and ${settings.judge_model} graded them.`)),
    h("div", { className: "exam-head" }, h("h2", {}, "Every question and answer"), h("label", { htmlFor: "exam-mode" }, "Search by "), pick),
    exam);
}

function row(r) {
  const right = !r.gold ? !r.answerable : r.section.rank === 1;
  const found = !r.gold ? (r.answerable ? "Answered, but should have refused" : "Refused, correctly")
    : r.section.rank ? `Right section ranked ${r.section.rank}` : "Right section not found";
  return h("details", {}, h("summary", {}, h("span", {}, r.question), h("small", { className: right ? "good" : "" }, found)),
    h("div", { className: "prose" }, markdown(r.answer),
      r.claims?.length ? h("table", { className: "claims" }, h("thead", {}, h("tr", {}, h("th", {}, "Claim"), h("th", {}, "What the docs say"))),
        h("tbody", {}, r.claims.map((c) => h("tr", {}, h("td", {}, markdown(c.claim)), h("td", {}, c.supported ? markdown(c.evidence) : "Not backed by the sources"))))) : null));
}
