"""Phase 1: check that the knowledge base and the evaluation questions agree with each other.

Run from the project root:  python scripts/validate_dataset.py
Exits with code 1 and lists every problem if anything is wrong.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KB_DIR = ROOT / "data" / "kb"
QUESTIONS = ROOT / "data" / "eval" / "questions.jsonl"
UNANSWERABLE = ROOT / "data" / "eval" / "unanswerable.jsonl"

EXPECTED_DOCS = 10
EXPECTED_QUESTIONS = 15
EXPECTED_TYPES = {"keyword": 5, "paraphrase": 5, "multi-doc": 3, "filtered": 2}
WORDS_RANGE = (400, 900)
HEADINGS_RANGE = (3, 6)
MIN_DOCS_WITH_CODE = 4
REQUIRED_FRONT_MATTER = ("doc_id", "category", "title")
REQUIRED_QUESTION_FIELDS = ("id", "question", "type", "gold_doc_ids", "gold_sections",
                            "filters", "reference_answer")

FENCE = re.compile(r"^\s*(```|~~~)")
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass
class Doc:
    path: Path
    meta: dict[str, str]
    body: str
    headings: list[str] = field(default_factory=list)
    code_blocks: list[str] = field(default_factory=list)

    @property
    def words(self) -> int:
        return len(self.body.split())


def parse_front_matter(text: str) -> tuple[dict[str, str] | None, str]:
    """Split '---\\nkey: value\\n---\\nbody' into (meta, body). meta is None if absent."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, text
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            meta = {}
            for line in lines[1:i]:
                if ":" in line:
                    key, value = line.split(":", 1)
                    meta[key.strip()] = value.strip()
            return meta, "\n".join(lines[i + 1:])
    return None, text


def scan_markdown(body: str) -> tuple[list[str], list[str]]:
    """Return (headings, code_blocks). Lines inside code fences are never headings."""
    headings, blocks, current, in_code = [], [], [], False
    for line in body.splitlines():
        if FENCE.match(line):
            if in_code:
                blocks.append("\n".join(current))
                current = []
            in_code = not in_code
            continue
        if in_code:
            current.append(line)
        elif m := HEADING.match(line):
            headings.append(m.group(2))
    return headings, blocks


def load_docs(kb_dir: Path, errors: list[str]) -> dict[str, Doc]:
    docs: dict[str, Doc] = {}
    for path in sorted(kb_dir.glob("*.md")):
        meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
        if meta is None:
            errors.append(f"{path.name}: missing front matter")
            continue
        missing = [k for k in REQUIRED_FRONT_MATTER if not meta.get(k)]
        if missing:
            errors.append(f"{path.name}: front matter missing {', '.join(missing)}")
            continue
        if meta["doc_id"] != path.stem:
            errors.append(f"{path.name}: doc_id '{meta['doc_id']}' should match the file name")
        if meta["doc_id"] in docs:
            errors.append(f"{path.name}: duplicate doc_id '{meta['doc_id']}'")
        headings, blocks = scan_markdown(body)
        docs[meta["doc_id"]] = Doc(path, meta, body, headings, blocks)
    return docs


def check_docs(docs: dict[str, Doc], errors: list[str]) -> None:
    if len(docs) != EXPECTED_DOCS:
        errors.append(f"expected {EXPECTED_DOCS} documents, found {len(docs)}")
    for doc in docs.values():
        name = doc.path.name
        if not WORDS_RANGE[0] <= doc.words <= WORDS_RANGE[1]:
            errors.append(f"{name}: {doc.words} words, expected {WORDS_RANGE[0]}-{WORDS_RANGE[1]}")
        if not HEADINGS_RANGE[0] <= len(doc.headings) <= HEADINGS_RANGE[1]:
            errors.append(f"{name}: {len(doc.headings)} headings, "
                          f"expected {HEADINGS_RANGE[0]}-{HEADINGS_RANGE[1]}")
    with_code = [d for d in docs.values() if d.code_blocks]
    if len(with_code) < MIN_DOCS_WITH_CODE:
        errors.append(f"only {len(with_code)} docs have a code block, expected {MIN_DOCS_WITH_CODE}+")
    if not any(line.lstrip().startswith("#") for d in with_code
               for block in d.code_blocks for line in block.splitlines()):
        errors.append("no code block contains a '#' comment line (needed to test the chunker)")


def load_jsonl(path: Path, errors: list[str]) -> list[dict]:
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            errors.append(f"{path.name} line {n}: invalid JSON ({e.msg})")
    return rows


def check_questions(questions: list[dict], docs: dict[str, Doc], errors: list[str]) -> None:
    if len(questions) != EXPECTED_QUESTIONS:
        errors.append(f"expected {EXPECTED_QUESTIONS} questions, found {len(questions)}")

    ids = Counter(q.get("id") for q in questions)
    for qid, count in ids.items():
        if count > 1:
            errors.append(f"question id '{qid}' appears {count} times")

    types = Counter(q.get("type") for q in questions)
    if dict(types) != EXPECTED_TYPES:
        errors.append(f"question types {dict(types)} differ from the plan {EXPECTED_TYPES}")

    for q in questions:
        qid = q.get("id", "?")
        missing = [k for k in REQUIRED_QUESTION_FIELDS if k not in q]
        if missing:
            errors.append(f"{qid}: missing field(s) {', '.join(missing)}")
            continue
        if not q["question"].strip() or not q["reference_answer"].strip():
            errors.append(f"{qid}: question and reference_answer must not be empty")

        gold = q["gold_doc_ids"]
        if not gold:
            errors.append(f"{qid}: gold_doc_ids is empty")
        unknown = [g for g in gold if g not in docs]
        if unknown:
            errors.append(f"{qid}: gold_doc_ids not found in the knowledge base: {unknown}")
            continue

        if q["type"] == "multi-doc" and len(gold) < 2:
            errors.append(f"{qid}: multi-doc questions need at least 2 gold docs")

        gold_headings = {h for g in gold for h in docs[g].headings}
        for section in q["gold_sections"]:
            if section not in gold_headings:
                errors.append(f"{qid}: gold section '{section}' is not a heading in {gold}")

        filters = q["filters"]
        if q["type"] == "filtered":
            if not isinstance(filters, dict) or not filters:
                errors.append(f"{qid}: filtered questions need a filters object")
                continue
            for key, value in filters.items():
                for g in gold:
                    if docs[g].meta.get(key) != value:
                        errors.append(f"{qid}: gold doc '{g}' has {key}="
                                      f"'{docs[g].meta.get(key)}', so filter {key}='{value}' "
                                      f"would hide it")
        elif filters is not None:
            errors.append(f"{qid}: only filtered questions may set filters")


def check_unanswerable(rows: list[dict], questions: list[dict], errors: list[str]) -> None:
    taken = {q.get("id") for q in questions}
    for row in rows:
        if not row.get("id") or not row.get("question"):
            errors.append(f"unanswerable.jsonl: every row needs an id and a question: {row}")
        elif row["id"] in taken:
            errors.append(f"unanswerable.jsonl: id '{row['id']}' is already used")
        else:
            taken.add(row["id"])


def validate(kb_dir: Path = KB_DIR, questions_path: Path = QUESTIONS,
             unanswerable_path: Path | None = UNANSWERABLE) -> tuple[list[str], dict, list]:
    """Return (errors, docs, questions). An empty error list means the dataset is valid."""
    errors: list[str] = []
    docs = load_docs(kb_dir, errors)
    check_docs(docs, errors)
    questions = load_jsonl(questions_path, errors)
    check_questions(questions, docs, errors)
    if unanswerable_path is not None and unanswerable_path.exists():
        check_unanswerable(load_jsonl(unanswerable_path, errors), questions, errors)
    return errors, docs, questions


def main() -> int:
    errors, docs, questions = validate()

    print(f"\n{'document':<26}{'category':<14}{'words':>6}{'headings':>10}{'code':>6}")
    for doc in docs.values():
        print(f"{doc.path.name:<26}{doc.meta['category']:<14}{doc.words:>6}"
              f"{len(doc.headings):>10}{len(doc.code_blocks):>6}")
    types = Counter(q.get("type") for q in questions)
    print(f"\n{len(questions)} questions: "
          + ", ".join(f"{t} {types.get(t, 0)}" for t in EXPECTED_TYPES))

    if errors:
        print(f"\n{len(errors)} problem(s) found:")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("\nDataset is valid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
