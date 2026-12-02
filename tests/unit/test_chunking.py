"""Phase 2: the heading-aware chunker."""
from pathlib import Path

from app.chunking import (chunk_document, estimate_tokens, merge_small, split_blocks,
                          split_large, split_sections, Section)
from app.ingest import load_folder
from app.schemas import Document


def doc(text, doc_id="d1"):
    return Document(doc_id=doc_id, category="api", title="Doc", text=text)


def para(word, n):
    return " ".join([word] * n)


def test_nested_heading_paths():
    md = ("# Top\nintro\n## A\na body\n### A1\na1 body\n## B\nb body\n# Other\nother body\n")
    paths = [s.path for s in split_sections(md)]
    assert paths == [["Top"], ["Top", "A"], ["Top", "A", "A1"], ["Top", "B"], ["Other"]]


def test_hash_comment_inside_code_fence_is_not_a_heading():
    md = ("# Title\n\nSome text.\n\n```bash\n# this is a comment\necho hi\n```\n\n"
          "## Next\nmore\n")
    sections = split_sections(md)
    assert [s.path for s in sections] == [["Title"], ["Title", "Next"]]
    assert "# this is a comment" in sections[0].body
    assert sections[0].body.count("```") == 2  # the whole code block stayed together


def test_tilde_fences_and_crlf_line_endings():
    md = "# T\r\n\r\nx\r\n~~~\r\n# not heading\r\n~~~\r\n## S\r\ny\r\n"
    assert [s.path for s in split_sections(md)] == [["T"], ["T", "S"]]


def test_section_with_no_body_is_skipped_but_kept_in_path():
    md = "# T\n## Empty\n### Child\nchild body\n"
    assert [s.path for s in split_sections(md)] == [["T", "Empty", "Child"]]


def test_long_section_splits_at_paragraphs_with_overlap():
    paragraphs = [para(f"para{i}", 60) for i in range(6)]    # ~90 tokens each
    pieces = split_large("\n\n".join(paragraphs), max_tokens=300)
    assert len(pieces) == 3
    assert all(estimate_tokens(p) <= 300 for p in pieces)
    for prev, nxt in zip(pieces, pieces[1:]):                # last paragraph carried over
        assert nxt.split("\n\n")[0] == prev.split("\n\n")[-1]
    assert all(p in "\n\n".join(pieces) for p in paragraphs)  # nothing lost


def test_long_section_never_splits_inside_code_fence():
    code = "```python\n" + "\n\n".join(f"x{i} = {i}" for i in range(80)) + "\n```"
    body = f"{para('intro', 30)}\n\n{code}\n\n{para('outro', 30)}"
    assert split_blocks(body)[1] == code                     # blank lines inside code kept
    pieces = split_large(body, max_tokens=100)
    assert any(p == code for p in pieces)                    # oversized block kept whole
    assert all(p.count("```") in (0, 2) for p in pieces)


def test_tiny_section_is_merged_into_sibling():
    sections = [Section(["T", "A"], "tiny"), Section(["T", "B"], para("b", 80))]
    merged = merge_small(sections, min_tokens=40)
    assert len(merged) == 1
    assert merged[0].path == ["T"]
    assert merged[0].body.startswith("## A\n\ntiny")
    assert "## B" in merged[0].body


def test_tiny_intro_merged_into_first_child_keeps_child_path():
    sections = [Section(["T"], "short intro"), Section(["T", "A"], para("a", 80))]
    merged = merge_small(sections, min_tokens=40)
    assert [m.path for m in merged] == [["T", "A"]]
    assert merged[0].body.startswith("short intro")


def test_tiny_last_section_merges_backwards():
    sections = [Section(["T", "A"], para("a", 80)), Section(["T", "B"], "tiny")]
    merged = merge_small(sections, min_tokens=40)
    assert len(merged) == 1 and merged[0].body.endswith("## B\n\ntiny")


def test_chunk_ids_are_deterministic_and_unique():
    text = "# T\n" + "\n".join(f"## S{i}\n{para('w', 50)}" for i in range(5))
    first, second = chunk_document(doc(text)), chunk_document(doc(text))
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert len({c.chunk_id for c in first}) == len(first)
    assert chunk_document(doc(text, "d2"))[0].chunk_id != first[0].chunk_id


def test_embed_text_starts_with_breadcrumb():
    chunk = chunk_document(doc("# Rate Limits\n## ERR_QUOTA_429\n" + para("wait", 60)))[0]
    assert chunk.breadcrumb == "Rate Limits › ERR_QUOTA_429"
    assert chunk.embed_text.startswith("Rate Limits › ERR_QUOTA_429\n\n")


def test_document_without_headings_uses_title():
    chunk = chunk_document(doc(para("plain", 60)))[0]
    assert chunk.heading_path == ["Doc"]


def test_knowledge_base_chunks():
    docs = load_folder(Path("data/kb"))
    chunks = [c for d in docs for c in chunk_document(d)]
    assert 40 <= len(chunks) <= 80
    h1 = {d.doc_id: split_sections(d.text)[0].path[0] for d in docs}
    for c in chunks:
        assert c.heading_path[0] == h1[c.doc_id]           # every breadcrumb starts at the H1
        assert c.text.strip()
        assert c.text.count("```") % 2 == 0      # no code block cut in half
    # every gold section from the eval set survives as a heading in some chunk's path or text
    headings = {h for c in chunks for h in c.heading_path}
    assert {"ERR_QUOTA_429", "Idempotency keys", "Single sign-on"} <= headings
