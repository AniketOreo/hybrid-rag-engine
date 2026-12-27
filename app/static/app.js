import { $ } from "./dom.js";
import { startAsk } from "./ask.js";
import { startOwn } from "./own.js";
import { showEvaluation } from "./evaluation.js";
import { showStats } from "./stats.js";

const pages = [...document.querySelectorAll("[data-page]")];
const enter = { evaluation: showEvaluation, stats: showStats };
let leave;

function route(first) {
  const name = location.hash.slice(1) || "ask";
  const page = pages.find((p) => p.dataset.page === name);
  if (!page) return;                       // an ordinary in-page link
  const swap = () => {
    leave?.();
    for (const p of pages) p.hidden = p !== page;
    for (const a of document.querySelectorAll(".top nav a")) {
      if (a.hash === `#${name}`) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    }
    leave = enter[name]?.(page);
    scrollTo(0, 0);
    if (!first) $("#main").focus({ preventScroll: true });
  };
  if (first === true || !document.startViewTransition) swap();
  else document.startViewTransition(swap);
}
addEventListener("hashchange", () => route(false));
route(true);
startAsk();
startOwn();
