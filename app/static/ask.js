import { $, api, day, h, markdown, ms } from "./dom.js";
import { showWork } from "./work.js";

const form = $("#ask-form"), input = $("#question"), button = $("button", form);
let map, latest = 0;

const modeOf = () => new FormData(form).get("mode");

export async function startAsk() {
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    if (input.value.trim()) ask(input.value.trim());
  });
  for (const radio of form.elements.mode) {
    radio.addEventListener("change", () => { if (input.value.trim() && !$("#result").hidden) ask(input.value.trim()); });
  }
  loadMap();
  api("/health").then((r) => { $("[value=hybrid_rerank]").parentElement.hidden = !r.reranker; }).catch(() => {});
  try {
    const questions = await api("/examples");
    if (!questions.length) return;
    $("#examples ul").replaceChildren(...questions.map((q) => h("li", {}, h("button", {
      type: "button", onclick: () => { input.value = q; ask(q); },
    }, q))));
    $("#examples").hidden = false;
    if (latest) return;                    // the visitor was faster
    const saved = await api("/examples/0");
    if (!latest) { input.value = questions[0]; show(questions[0], saved, saved.trace); }
  } catch { /* the page works without examples */ }
}

async function loadMap() {
  try {
    const [{ LibraryMap }, points] = await Promise.all([import("./map.js"), api("/map")]);
    map = new LibraryMap($("#map"), $("#map-label"), points);
    map.mark(...marks);
  } catch { $(".map").hidden = true; }     // no WebGL: the lists below show the same sections
}
let marks = [[], []];
const mark = (found, used) => { marks = [found, used]; map?.mark(found, used); };

async function ask(question) {
  const turn = ++latest, mode = modeOf();
  const current = () => turn === latest;
  button.disabled = true;
  $("#result").hidden = false;
  $("#result").setAttribute("aria-busy", "true");
  $("#sources").replaceChildren();
  $("#work").classList.add("stale");
  $("#answer").replaceChildren(h("h2", {}, question), h("p", { className: "status" }, mode === "hybrid_rerank" ? "Searching, reranking and writing…" : "Searching the docs…"),
    h("div", { className: "skeleton", ariaHidden: "true" }, h("i"), h("i"), h("i")));
  if ($("#result").getBoundingClientRect().top > innerHeight * 0.8) {    // phones: the answer is below the map
    input.blur();
    $("#result").scrollIntoView({ behavior: "smooth" });
  }
  mark([], []);
  map?.spin(true);

  // The search alone takes a moment, so its result is shown while Gemini is still writing.
  // Reranking is slow: there, one request does both.
  const together = mode === "hybrid_rerank";
  let trace = null;
  const search = together ? null : api("/search", { question, mode, debug: true }).then((r) => {
    trace = r;
    if (!current() || $("#result").getAttribute("aria-busy") !== "true") return;
    mark(r.final.map((x) => x.chunk_id), []);
    $(".status", $("#answer")).textContent = `Writing an answer from ${r.final.length} sections…`;
    showWork($("#work"), r, null, highlight);
  }).catch(() => {});                      // the answer request reports the problem
  try {
    const r = await api("/query", { question, mode, debug: together });
    await Promise.race([search, new Promise((done) => setTimeout(done, 3000))]);
    if (current()) show(question, r, r.trace ?? trace);
  } catch (e) {
    if (current()) showError(question, e.message);
  } finally {
    if (current()) { button.disabled = false; map?.spin(false); $("#result").removeAttribute("aria-busy"); }
  }
}

function showError(question, message) {
  mark([], []);
  $("#work").hidden = true;
  $("#answer").replaceChildren(h("h2", {}, question), h("p", { className: "status error" }, message),
    h("button", { type: "button", className: "plain", onclick: () => ask(question) }, "Try again"));
}

const highlight = (id) => map?.point(id);

function origin(r) {
  if (r.saved_at) return `Saved answer from ${day(r.saved_at)}`;
  if (r.cache_hit) return `Asked before, so it came from memory in ${ms(r.latency_ms.total)}`;
  return `Written live in ${ms(r.latency_ms.total)}`;
}

function show(question, r, trace) {
  const used = r.citations.map((c) => c.chunk_id);
  mark(trace?.final.map((x) => x.chunk_id) ?? [], used);
  const open = (n) => {
    const source = $(`#source-${n}`);
    if (!source) return;
    source.open = true;
    source.scrollIntoView({ block: "nearest", behavior: "smooth" });
    $("summary", source).focus({ preventScroll: true });
  };
  const cite = (n) => h("button", {
    type: "button", className: "cite", ariaLabel: `Source ${n}`, onclick: () => open(n),
    onpointerenter: () => highlight(r.citations.find((c) => c.n === n)?.chunk_id),
    onpointerleave: () => highlight(null),
  }, String(n));
  $("#answer").replaceChildren(
    h("h2", {}, question), h("p", { className: "status" }, origin(r)),
    h("div", { className: "prose" }, r.answerable ? markdown(r.answer, cite)
      : [h("p", {}, "The docs don’t answer this, so the engine won’t guess."),
         h("p", { className: "quiet" }, "It read the closest sections it found and none of them held the answer.")]),
    ...r.notes.map((n) => h("p", { className: "quiet" }, `Note: ${n}`)));

  const texts = new Map(trace?.final.map((x) => [x.chunk_id, x.text]));
  $("#sources").replaceChildren(...(r.citations.length ? [h("h3", {}, "Sources")] : []), ...r.citations.map((c) =>
    h("details", { id: `source-${c.n}`, onpointerenter: () => highlight(c.chunk_id), onpointerleave: () => highlight(null) },
      h("summary", {}, h("span", { className: "cite" }, String(c.n)), h("span", {}, c.section)),
      h("div", { className: "passage" }, texts.get(c.chunk_id) ?? `${c.snippet}…`))));
  $("#result").hidden = false;
  if (trace) showWork($("#work"), trace, r, highlight);
  else $("#work").hidden = true;
}
