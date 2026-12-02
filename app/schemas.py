"""Pydantic models shared by the ingest pipeline and the API."""
from pydantic import BaseModel, Field, model_validator

DOC_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"
BREADCRUMB_SEP = " › "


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
