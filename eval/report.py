"""Turn per-question rows into a summary, a Markdown table and reports/latest.json."""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from app.config import Settings
from eval.metrics import mean, percentile

COLUMNS = [  # (header, summary key, format)
    ("Doc R@1", "doc_recall@1", "{:.2f}"), ("Doc R@5", "doc_recall@5", "{:.2f}"),
    ("Doc MRR", "doc_mrr", "{:.2f}"),
    ("Section R@1", "section_recall@1", "{:.2f}"), ("Section R@5", "section_recall@5", "{:.2f}"),
    ("Section MRR", "section_mrr", "{:.2f}"),
    ("Faithfulness", "faithfulness", "{:.2f}"), ("Wrongly refused", "wrongly_refused", "{}"),
    ("Correctly refused", "correctly_refused", "{}"),
    ("p95 search", "p95_search_ms", "{:.0f} ms"), ("Median total", "p50_total_ms", "{:.0f} ms"),
    ("p95 total", "p95_total_ms", "{:.0f} ms"),
    ("Context tokens", "context_tokens", "{:.0f}"),
]


def summarise(rows: list[dict]) -> dict:
    """One mode's rows -> its scores."""
    graded = [r for r in rows if "gold" in r]
    out: dict = {"questions": len(graded)}
    for level in ("doc", "section"):
        for key in [k for k in graded[0][level] if k.startswith("recall@")]:
            out[f"{level}_{key}"] = mean(r[level][key] for r in graded)
        out[f"{level}_mrr"] = mean(r[level]["rr"] for r in graded)
    out["p95_search_ms"] = percentile([ms for r in graded for ms in r["search_ms"]], 95)
    out["context_tokens"] = mean(r["context_tokens"] for r in graded)
    out["candidate_tokens"] = mean(r["candidate_tokens"] for r in graded)
    if "answer" in graded[0]:
        claims = [c for r in graded for c in r.get("claims", [])]
        answered = [r for r in graded if r["answerable"]]
        judged = [r for r in answered if "claims" in r]
        impossible = [r for r in rows if "gold" not in r]
        # a score over only some of the answers can't be compared, so it waits for the rest
        complete = len(judged) == len(answered)
        out |= {"faithfulness": mean(r["faithfulness"] for r in judged) if complete else None,
                "judged": f"{len(judged)}/{len(answered)}",
                "claims_supported": f"{sum(c['supported'] for c in claims)}/{len(claims)}",
                "uncited_answers": sum(r["answerable"] and not r["citations"] for r in graded),
                "wrongly_refused": f"{sum(not r['answerable'] for r in graded)}/{len(graded)}",
                "correctly_refused":
                    f"{sum(not r['answerable'] for r in impossible)}/{len(impossible)}",
                "p50_total_ms": percentile([r["total_ms"] for r in graded], 50),
                "p95_total_ms": percentile([r["total_ms"] for r in graded], 95)}
    return out


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def build_report(rows: list[dict], settings: Settings) -> dict:
    rows = [{k: v for k, v in r.items() if k != "context"} for r in rows]
    modes = list(dict.fromkeys(r["mode"] for r in rows))
    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(git("status", "--porcelain", "--", "app", "eval", "data")),
        "dataset": "eval-v1",
        "settings": {k: getattr(settings, k) for k in (
            "embed_model", "embed_dim", "gen_model", "judge_model", "reranker_model",
            "candidates_k", "final_k", "rrf_k")},
        "summary": {m: summarise([r for r in rows if r["mode"] == m]) for m in modes},
        "rows": rows,
    }


def to_markdown(report: dict) -> str:
    summary = report["summary"]
    columns = [c for c in COLUMNS if all(c[1] in s for s in summary.values())]
    lines = ["| Mode | " + " | ".join(c[0] for c in columns) + " |",
             "|---" * (len(columns) + 1) + "|"]
    for mode, s in summary.items():
        cells = ["-" if s[key] is None else fmt.format(s[key]) for _, key, fmt in columns]
        lines.append(f"| `{mode}` | " + " | ".join(cells) + " |")

    waiting = [f"`{m}` ({s['judged']} answers judged)" for m, s in summary.items()
               if "judged" in s and len(set(s["judged"].split("/"))) > 1]
    if waiting:
        lines += ["", "Faithfulness not finished for " + ", ".join(waiting) + "."]
    lines += ["", "Questions where the modes rank the right section differently "
              "(- = not in the first 5):", ""]
    ranks: dict[str, dict] = {}
    for r in report["rows"]:
        if "gold" in r:
            ranks.setdefault(f"{r['id']} {r['question']}", {})[r["mode"]] = r["section"]["rank"] or "-"
    lines += [f"- {q}: " + ", ".join(f"{m} {rank}" for m, rank in by_mode.items())
              for q, by_mode in ranks.items() if len(set(by_mode.values())) > 1] or ["- none"]
    return "\n".join(lines)


def write_report(report: dict, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    stamp = report["created_at"][:19].replace(":", "").replace("-", "")
    (folder / f"eval_{stamp}.md").write_text(to_markdown(report) + "\n", encoding="utf-8")
    latest = folder / "latest.json"
    latest.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return latest
