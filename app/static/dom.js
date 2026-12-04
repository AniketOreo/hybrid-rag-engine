// Small helpers. Text always goes in as text nodes, never as HTML.
export const $ = (selector, root = document) => root.querySelector(selector);

export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "vars") for (const [name, value] of Object.entries(v)) el.style.setProperty(name, value);
    else if (k in el && k !== "list") el[k] = v;
    else el.setAttribute(k, v);
  }
  el.append(...children.flat().filter((c) => c != null && c !== false));
  return el;
}

export async function api(path, body) {
  let r;
  try {
    r = await fetch(path, body && {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
  } catch {
    throw new Error("The server can't be reached. Check your connection and try again.");
  }
  const data = await r.json().catch(() => null);
  if (r.ok) return data;
  if (r.status === 429) throw new Error(`That was a lot of questions. Try again in ${r.headers.get("Retry-After") ?? 60} seconds.`);
  throw new Error(typeof data?.detail === "string" ? data.detail : `The server answered with error ${r.status}.`);
}

export const ms = (n) => (n >= 1000 ? `${(n / 1000).toFixed(1)} s` : n >= 10 || n === 0 ? `${Math.round(n)} ms` : `${n.toFixed(1)} ms`);
export const day = (iso) => new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" });
export const plural = (n, word) => `${n.toLocaleString("en")} ${word}${n === 1 ? "" : "s"}`;

// The Markdown Gemini uses in answers: paragraphs, lists, **bold**, `code` and [n] citations
const INLINE = /(\*\*.+?\*\*|`[^`]+`|\[\d+(?:\s*,\s*\d+)*\])/;

function inline(text, cite) {
  return text.split(INLINE).filter(Boolean).flatMap((part) => {
    if (part.length > 4 && part.startsWith("**") && part.endsWith("**")) return h("strong", {}, inline(part.slice(2, -2), cite));
    if (part.length > 2 && part.startsWith("`") && part.endsWith("`")) return h("code", {}, part.slice(1, -1));
    if (INLINE.test(part) && part.startsWith("[")) return part.match(/\d+/g).map((n) => cite(Number(n)));
    return part;
  });
}

export function markdown(text, cite = (n) => `[${n}]`) {
  const out = [];
  for (const line of text.split("\n")) {
    const item = line.match(/^\s*(?:[-*]|(\d+)\.)\s+(.*)/);
    if (item) {
      const tag = item[1] ? "OL" : "UL";
      if (out.at(-1)?.tagName !== tag) out.push(h(tag));
      out.at(-1).append(h("li", {}, inline(item[2], cite)));
    } else if (line.trim()) out.push(h("p", {}, inline(line.replace(/^#+\s*/, ""), cite)));
  }
  return out;
}

// One tooltip for the whole page; it only repeats what is also written out elsewhere
export function tip(el, ...content) {
  const box = $("#tip-box");
  const show = () => {
    box.replaceChildren(...content.map((c, i) => h(i ? "span" : "strong", {}, c)));
    box.hidden = false;
    const r = el.getBoundingClientRect(), b = box.getBoundingClientRect();
    const left = Math.min(Math.max(8, r.left + r.width / 2 - b.width / 2), innerWidth - b.width - 8);
    const top = r.top - b.height - 8 < 8 ? r.bottom + 8 : r.top - b.height - 8;
    box.style.translate = `${left}px ${top}px`;
  };
  const hide = () => { box.hidden = true; };
  el.addEventListener("pointerenter", show);
  el.addEventListener("pointerleave", hide);
  el.addEventListener("focus", show);
  el.addEventListener("blur", hide);
  return el;
}
addEventListener("scroll", () => { $("#tip-box").hidden = true; }, { passive: true });
addEventListener("keydown", (e) => { if (e.key === "Escape") $("#tip-box").hidden = true; });
