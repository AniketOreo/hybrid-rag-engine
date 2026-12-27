// "Try it on your own documents": upload a few files into a temporary workspace, then ask them.
import { $, api, h, plural } from "./dom.js";
import { useWorkspace } from "./ask.js";

const KEY = "rag-workspace";               // this tab only: the workspace is gone within the hour
const panel = $("#own"), open = $("#own-open"), form = $("#own-form"), status = $("#own-status");
const text = $("#own-text"), picker = $("#own-files"), build = $("#own-build"), bar = $("#ws-bar");
const kb = (bytes) => `${Math.max(1, Math.round(bytes / 1000))} KB`;
const size = (s) => new TextEncoder().encode(s).length;
let limits;

export async function startOwn() {
  try {
    limits = (await api("/health")).workspaces;
  } catch { return; }
  if (!limits) return;                     // switched off on this server
  open.hidden = false;
  $("#own-facts").replaceChildren(
    h("li", {}, `Up to ${plural(limits.max_files, "file")}, ${kb(limits.max_bytes)} in total`),
    h("li", {}, "Headings (#, ##) make the best sections, but plain text works too"),
    h("li", {}, `Only you can search them, and they are deleted after ${plural(Math.round(limits.ttl_minutes), "minute")}`));
  open.addEventListener("click", () => show(true));
  $("#own-cancel").addEventListener("click", () => { show(false); open.focus(); });
  picker.addEventListener("change", list);
  text.addEventListener("input", list);
  form.addEventListener("submit", (e) => { e.preventDefault(); create(); });

  const saved = sessionStorage.getItem(KEY);
  if (saved) api(`/workspaces/${saved}`).then(activate).catch(() => sessionStorage.removeItem(KEY));
}

function show(on) {
  panel.hidden = !on;
  open.setAttribute("aria-expanded", String(on));
  if (on) {
    panel.scrollIntoView({ behavior: "smooth", block: "start" });
    text.focus({ preventScroll: true });
  }
}

// What will be sent, with a problem next to the file it concerns
function problems() {
  const files = [...picker.files], out = [];
  for (const f of files) {
    if (!limits.suffixes.some((s) => f.name.toLowerCase().endsWith(s))) out.push([f, "not .md or .txt"]);
  }
  const count = files.length + (text.value.trim() ? 1 : 0);
  if (count > limits.max_files) out.push([null, `That is ${count} documents; the limit is ${limits.max_files}.`]);
  return out;
}

function list() {
  const bad = new Map(problems().filter(([f]) => f).map(([f, why]) => [f, why]));
  $("#own-list").replaceChildren(...[...picker.files].map((f) =>
    h("li", { className: bad.has(f) ? "bad" : "" }, h("span", {}, f.name), h("small", {}, bad.get(f) ?? kb(f.size)))));
  status.classList.remove("error");
  status.textContent = "";
}

async function create() {
  const issues = problems();
  if (issues.length) return fail(issues[0][0] ? `${issues[0][0].name} is ${issues[0][1]}.` : issues[0][1]);
  const files = await Promise.all([...picker.files].map(async (f) => ({ name: f.name, text: await f.text() })));
  if (text.value.trim()) files.unshift({ name: "pasted-text.md", text: text.value });
  if (!files.length) return fail("Paste some text or add a file first.");
  const total = files.reduce((sum, f) => sum + size(f.text), 0);
  if (total > limits.max_bytes) return fail(`That is ${kb(total)}; the limit is ${kb(limits.max_bytes)}.`);

  build.disabled = true;
  status.classList.remove("error");
  status.textContent = `Cutting ${plural(files.length, "document")} into sections and turning them into numbers…`;
  try {
    const info = await api("/workspaces", { files });
    sessionStorage.setItem(KEY, info.workspace_id);
    form.reset();
    list();
    show(false);
    activate(info);
    $("#question").focus();
  } catch (e) {
    fail(e.message);
  } finally {
    build.disabled = false;
  }
}

function fail(message) {
  status.classList.add("error");
  status.textContent = message;
}

function activate(info) {
  useWorkspace(info);
  open.hidden = true;
  bar.replaceChildren(
    h("ul", { ariaLabel: "Your documents" }, info.documents.map((d) => h("li", {}, d.title))),
    h("div", {},
      h("button", { type: "button", onclick: leave }, "Back to the Orbitly docs"),
      h("button", { type: "button", onclick: remove }, "Delete my documents now")));
  bar.hidden = false;
}

function leave() {
  sessionStorage.removeItem(KEY);
  bar.hidden = true;
  open.hidden = false;
  useWorkspace(null);
  $("#question").focus();
}

async function remove() {
  const id = sessionStorage.getItem(KEY);
  leave();
  if (id) await fetch(`/workspaces/${id}`, { method: "DELETE" }).catch(() => {});
}
