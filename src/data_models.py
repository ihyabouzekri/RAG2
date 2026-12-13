from pydantic import BaseModel, Field, StringConstraints, StrictInt
from typing import List, Annotated
import uuid


class MinimalSource(BaseModel):
    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    question_id: str = Field(default_factory=lambda:
    str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    answer: str


class StudentSearchResults(BaseModel):
    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    search_results: List[MinimalAnswer]
    k: int


class AnsweredDataset(BaseModel):
    rag_questions: List[AnsweredQuestion]


valid_str = Annotated[str, StringConstraints(strip_whitespace=True, min_length=10)]


class Chunk(BaseModel):
    chunk_id: StrictInt
    path: str
    start_offset: StrictInt
    end_offset: StrictInt
    content: str


class Chunks(BaseModel):
    chunks: list[Chunk]


class Indexes(BaseModel):
    tokens: dict[str, list[tuple[StrictInt, StrictInt]]]
    idfs: dict[str, float]
    lenghts: list[StrictInt]
    avg_len: float