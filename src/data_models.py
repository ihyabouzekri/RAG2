"""Pydantic models for datasets, search results, chunks and indexes."""

from pydantic import BaseModel, Field, StringConstraints, StrictInt
from typing import List, Annotated
import uuid


class MinimalSource(BaseModel):
    """Location of a text span inside a source file."""
    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """A question with a unique identifier and no answer."""
    question_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question with its reference sources and answer."""
    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A dataset of answered or unanswered questions."""
    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """The sources retrieved for one question."""
    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Search results for one question plus the generated answer."""
    answer: str


class StudentSearchResults(BaseModel):
    """Search results for a set of questions, with k."""
    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Search results and answers for a set of questions, with k."""
    search_results: List[MinimalAnswer]
    k: int


class AnsweredDataset(BaseModel):
    """A dataset in which every question is answered."""
    rag_questions: List[AnsweredQuestion]


valid_str = Annotated[str, StringConstraints(
    strip_whitespace=True, min_length=10)]


class Chunk(BaseModel):
    """A slice of a corpus file and its character offsets."""
    chunk_id: StrictInt
    path: str
    start_offset: StrictInt
    end_offset: StrictInt
    content: str


class Chunks(BaseModel):
    """The list of all chunks."""
    chunks: list[Chunk]


class Indexes(BaseModel):
    """Inverted index and statistics used by BM25."""
    tokens: dict[str, list[tuple[StrictInt, StrictInt]]]
    idfs: dict[str, float]
    lenghts: list[StrictInt]
    avg_len: float
