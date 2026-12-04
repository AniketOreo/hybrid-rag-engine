// "How it found the sources": the two searches on the sides, the combined ranking between them
import { h, ms } from "./dom.js";

const SHOWN = 8;
const svg = (tag, attrs) => {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  return el;
};
let watcher;

function list(kind, title, hint, hits, used, sent, move) {
  return h("section", { className: `ranking ${kind}` }, h("h3", {}, title), h("p", {}, hint),
    hits.length ? h("ol", {}, hits.map((x, i) => {
      const name = x.heading_path.at(-1) ?? x.title;
      return h("li", { "data-id": x.chunk_id, className: [used.has(x.chunk_id) && "used", i === sent - 1 && i < hits.length - 1 && "last-sent"].filter(Boolean).join(" ") },
        h("b", {}, String(i + 1)), h("span", {}, name, h("small", {}, name === x.title ? "Introduction" : x.title)),
        move && x.prev_rank ? h("em", {}, x.prev_rank === i + 1 ? "same place" : `was ${x.prev_rank}`) : null);
    })) : h("p", { className: "quiet" }, "No section contains these words."));
}

export function showWork(root, trace, response, highlight) {
  const used = new Set(response?.citations.map((c) => c.chunk_id));
  const { mode } = trace, hybrid = mode !== "dense";
  const top = (hits) => (hits ?? []).slice(0, SHOWN);
  const sent = trace.final.length;

  const meaning = list("meaning", "Meaning search", "Sections that say something similar", top(hybrid ? trace.dense_hits : trace.candidates), used, hybrid ? 0 : sent);
  const columns = h("div", { className: hybrid ? "merge" : "merge single" }, meaning);
  if (hybrid) {
    columns.append(
      list("combined", "Combined", mode === "hybrid" ? `The first ${sent} go to Gemini` : "Goes to the reranker", top(trace.candidates), used, mode === "hybrid" ? sent : 0),
      list("keyword", "Keyword search", "Sections with the same words", top(trace.sparse_hits), used, 0));
  }
  const reranked = mode === "hybrid_rerank" ? list("reranked", "Reranked", `A small model reads the best ${trace.candidates.length} closely. These ${sent} go to Gemini`, trace.final, used, 0, true) : null;

  root.replaceChildren(h("h2", {}, "How it found the sources"), columns, ...(reranked ? [reranked] : []), ...(response ? [timing(response)] : []));
  root.hidden = false;
  root.classList.remove("stale");
  watcher?.disconnect();
  if (hybrid) {
    const lines = svg("svg", { class: "lines", "aria-hidden": "true" });
    columns.append(lines);
    watcher = new ResizeObserver(() => drawLines(columns, lines, used));
    watcher.observe(columns);
  }
  const focus = (id) => {
    highlight(id);
    for (const el of root.querySelectorAll("[data-id]")) el.classList.toggle("same", el.dataset.id === id);
    columns.classList.toggle("focusing", Boolean(id));
  };
  for (const li of root.querySelectorAll("li[data-id]")) {
    li.addEventListener("pointerenter", () => focus(li.dataset.id));
    li.addEventListener("pointerleave", () => focus(null));
  }
}

function drawLines(columns, lines, used) {
  lines.replaceChildren();
  const box = columns.getBoundingClientRect();
  const find = (kind) => new Map([...columns.querySelectorAll(`.${kind} li`)].map((li) => [li.dataset.id, li.getBoundingClientRect()]));
  const centre = find("combined");
  for (const kind of ["meaning", "keyword"]) {
    for (const [id, from] of find(kind)) {
      const to = centre.get(id);
      if (!to) continue;
      const left = kind === "meaning";
      const x1 = (left ? from.right : from.left) - box.left, x2 = (left ? to.left : to.right) - box.left;
      if (left ? x2 <= x1 : x1 <= x2) return;       // stacked on a narrow screen: nothing to connect
      const y1 = from.top + from.height / 2 - box.top, y2 = to.top + to.height / 2 - box.top, mid = (x1 + x2) / 2;
      lines.append(svg("path", {
        d: `M${x1} ${y1}C${mid} ${y1} ${mid} ${y2} ${x2} ${y2}`, pathLength: 1, "data-id": id,
        class: `${kind}${used.has(id) ? " used" : ""}`,
      }));
    }
  }
}

const STAGES = [["embed", "Understanding the question"], ["cache_lookup", "Checking memory"], ["retrieve", "Searching"], ["rerank", "Reranking"], ["generate", "Writing the answer"]];

function timing(r) {
  if (r.cache_hit) return h("p", { className: "quiet" }, "The answer came from memory this time. The rankings show how the search finds it.");
  const ran = STAGES.filter(([key]) => r.latency_ms[key] > 0);
  return h("section", { className: "timing" }, h("h3", {}, `Where the ${ms(r.latency_ms.total)} went`),
    h("div", { className: "bar", ariaHidden: "true" }, ran.map(([key]) => h("i", { className: key, vars: { "--share": r.latency_ms[key] } }))),
    h("ul", {}, ran.map(([key, label]) => h("li", {}, h("i", { className: key }), label, " ", h("b", {}, ms(r.latency_ms[key]))))));
}
