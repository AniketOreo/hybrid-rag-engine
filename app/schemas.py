"""Pydantic models shared by the ingest pipeline and the API."""
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.filters import FilterValue, validate_filters

DOC_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"
WORKSPACE_PATTERN = r"^[0-9a-f]{16}$"
BREADCRUMB_SEP = " › "

Mode = Literal["dense", "hybrid", "hybrid_rerank"]


class Document(BaseModel):
    doc_id: str = Field(pattern=DOC_ID_PATTERN)
    category: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=200_000, description="Markdown body")
    source: str = Field(default="", max_length=300)

    @model_validator(mode="after")
    def _default_source(self):
        if not self.source:
            self.source = f"api:{self.doc_id}"
        return self


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    source: str
    category: str
    title: str
    chunk_index: int
    heading_path: list[str]
    text: str
    token_count: int
    embed_hash: str = ""   # hash of embed model + dim + embed_text; lets re-ingest reuse vectors
    bm25_len: int = 0      # BM25 document length |d| (tokens in embed_text)

    @property
    def breadcrumb(self) -> str:
        return BREADCRUMB_SEP.join(self.heading_path) or self.title

    @property
    def embed_text(self) -> str:
        """What gets embedded: the heading path gives a short section its context."""
        return f"{self.breadcrumb}\n\n{self.text}"


class IngestRequest(BaseModel):
    documents: list[Document] | None = Field(default=None, max_length=500)
    path: str | None = Field(default=None, max_length=300,
                             description="Folder of .md files inside INGEST_ROOT")

    @model_validator(mode="after")
    def _exactly_one_source(self):
        if (self.documents is None) == (self.path is None):
            raise ValueError("send either 'documents' or 'path', not both")
        return self


class IngestResponse(BaseModel):
    documents: int
    chunks: int
    embedded: int = Field(description="chunks sent to Gemini; unchanged chunks reuse vectors")
    corpus_version: int
    doc_ids: list[str]


class Hit(BaseModel):
    """One retrieved chunk. `score` depends on the stage: cosine (dense), BM25 (sparse),
    RRF (hybrid; rank-based, not a 0-1 similarity) or reranker score (Phase 5)."""
    chunk_id: str
    doc_id: str
    source: str
    category: str
    title: str
    heading_path: list[str]
    text: str
    score: float
    rank: int
    prev_rank: int | None = None         # rank before reranking (demo shows movement, e.g. ↑3)
    rerank_score: float | None = None    # cross-encoder relevance, set in hybrid_rerank mode

    @property
    def breadcrumb(self) -> str:
        return BREADCRUMB_SEP.join(self.heading_path) or self.title


class RetrievalResult(BaseModel):
    question: str
    mode: Mode
    filters: dict[str, FilterValue] | None = None
    final: list[Hit]
    candidates: list[Hit]
    dense_hits: list[Hit] | None = None     # debug only: the two branches before fusion
    sparse_hits: list[Hit] | None = None
    timings: dict[str, float]               # milliseconds
    notes: list[str] = Field(default_factory=list)
    query_vector: list[float] | None = Field(default=None, exclude=True)  # reused by the cache


class SearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    mode: Mode = "hybrid"
    filters: dict[str, FilterValue] | None = None
    debug: bool = False
    workspace: str | None = Field(default=None, pattern=WORKSPACE_PATTERN,
                                  description="Search a temporary workspace instead of the main library")

    @field_validator("question")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be blank")
        return v.strip()

    @field_validator("filters")
    @classmethod
    def _known_filters(cls, v):
        return validate_filters(v)


class Citation(BaseModel):
    n: int                 # the [n] marker in the answer
    chunk_id: str
    doc_id: str
    source: str
    section: str
    snippet: str


class ConflictSide(BaseModel):
    """What one of two disagreeing sources says. It may be a source the answer doesn't cite."""
    n: int                 # the source's number, the same as in the answer's [n] markers
    chunk_id: str
    doc_id: str
    source: str
    section: str
    value: str             # e.g. "80%"
    quote: str             # the sentence that says so, checked to be in the source


class Conflict(BaseModel):
    topic: str             # e.g. "Minimum attendance"
    sides: list[ConflictSide]   # always two, from different documents


class QueryRequest(SearchRequest):
    """Same inputs as /search, plus use_cache. debug also skips the cache."""
    use_cache: bool = True
    check_conflicts: bool = Field(default=False, description=
                                  "Also report sources that disagree. Costs a second Gemini call.")


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    answerable: bool
    cache_hit: bool = False
    mode: Mode
    latency_ms: dict[str, float]     # per stage, plus total
    notes: list[str] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)   # only with check_conflicts
    trace: RetrievalResult | None = None   # debug only
    saved_at: str | None = None      # set when this is a stored example, not a live answer


class UploadedFile(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    text: str = Field(max_length=1_000_000)   # the real limit is WORKSPACE_MAX_BYTES, checked later


class WorkspaceRequest(BaseModel):
    files: list[UploadedFile] = Field(min_length=1, max_length=50)


class WorkspaceDocument(BaseModel):
    doc_id: str
    title: str
    source: str
    chunks: int


class WorkspaceInfo(BaseModel):
    workspace_id: str
    expires_at: str               # ISO 8601, UTC
    documents: list[WorkspaceDocument]
    chunks: int
