"""Phase 1: the knowledge base and eval questions pass validation, and the validator
catches the mistakes it is meant to catch."""
import json
import shutil

import pytest

from scripts.validate_dataset import KB_DIR, QUESTIONS, parse_front_matter, scan_markdown, validate


@pytest.fixture
def dataset(tmp_path):
    """A writable copy of the real dataset."""
    kb = tmp_path / "kb"
    shutil.copytree(KB_DIR, kb)
    questions = tmp_path / "questions.jsonl"
    shutil.copy(QUESTIONS, questions)
    return kb, questions


def read_questions(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_questions(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_real_dataset_is_valid():
    errors, docs, questions = validate()
    assert errors == []
    assert len(docs) == 10
    assert len(questions) == 15


def test_comment_inside_code_block_is_not_a_heading():
    headings, blocks = scan_markdown("# Title\n\n```yaml\n# not a heading\nkey: 1\n```\n## Real\n")
    assert headings == ["Title", "Real"]
    assert blocks == ["# not a heading\nkey: 1"]


def test_front_matter_is_parsed():
    meta, body = parse_front_matter("---\ndoc_id: a\ncategory: api\ntitle: A\n---\n# A\n")
    assert meta == {"doc_id": "a", "category": "api", "title": "A"}
    assert body.strip() == "# A"


def test_duplicate_question_id_is_caught(dataset):
    kb, qpath = dataset
    rows = read_questions(qpath)
    rows[1]["id"] = rows[0]["id"]
    write_questions(qpath, rows)
    errors, _, _ = validate(kb, qpath, None)
    assert any("appears 2 times" in e for e in errors)


def test_unknown_gold_doc_is_caught(dataset):
    kb, qpath = dataset
    rows = read_questions(qpath)
    rows[0]["gold_doc_ids"] = ["does-not-exist"]
    write_questions(qpath, rows)
    errors, _, _ = validate(kb, qpath, None)
    assert any("not found in the knowledge base" in e for e in errors)


def test_missing_front_matter_is_caught(dataset):
    kb, qpath = dataset
    doc = kb / "errors.md"
    _, body = parse_front_matter(doc.read_text(encoding="utf-8"))
    doc.write_text(body, encoding="utf-8")
    errors, _, _ = validate(kb, qpath, None)
    assert any("errors.md: missing front matter" in e for e in errors)


def test_wrong_type_mix_is_caught(dataset):
    kb, qpath = dataset
    rows = read_questions(qpath)
    rows = [dict(r, type="keyword") if r["type"] == "paraphrase" else r for r in rows]
    write_questions(qpath, rows)
    errors, _, _ = validate(kb, qpath, None)
    assert any("differ from the plan" in e for e in errors)


def test_filter_that_hides_the_gold_doc_is_caught(dataset):
    kb, qpath = dataset
    rows = read_questions(qpath)
    filtered = next(r for r in rows if r["type"] == "filtered")
    filtered["filters"] = {"category": "sdks"}
    write_questions(qpath, rows)
    errors, _, _ = validate(kb, qpath, None)
    assert any("would hide it" in e for e in errors)


def test_unknown_gold_section_is_caught(dataset):
    kb, qpath = dataset
    rows = read_questions(qpath)
    rows[0]["gold_sections"] = ["No Such Heading"]
    write_questions(qpath, rows)
    errors, _, _ = validate(kb, qpath, None)
    assert any("is not a heading" in e for e in errors)
