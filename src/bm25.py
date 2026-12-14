"""BM25 retrieval over the indexed corpus chunks."""

from .data_models import MinimalSearchResults, Chunks, Indexes
import re
import sys
from typing import Any
from collections import defaultdict
from pydantic import ValidationError
from .io_manager import IOManager

# scores[chunk_id] += idf * (
#           (tf * (k1 + 1)) / (tf + k1 * (1 - b + (b * doc_len / avgld))))


class BM25():
    """Rank chunks against queries with the BM25 scoring function."""

    def __init__(self) -> None:
        """Load the chunks and indexes from disk and validate them.

        Validation errors are printed then exit.
        """
        try:
            self.chunks: list[dict[str, Any]] = IOManager.load_data(
                "data/processed/chunks.json")
            Chunks(chunks=self.chunks)

            self.indexes: dict[str, Any] = IOManager.load_data(
                "data/processed/indexes.json")
            Indexes(**self.indexes)
        except ValidationError as e:
            print("Error while Validating Chunks/indexing:")
            for err in e.errors():
                print(f"{err['loc']}: {err['msg']}")
            sys.exit(1)

    @staticmethod
    def _splitter(query: str) -> list[str]:
        """Split a query into lowercase word tokens.

        Args:
            query: Text to tokenize.

        Returns:
            The list of tokens.
        """
        return re.findall(r'\w+', query.lower())

    def _get_chunks_details(
        self,
        chunk_ids: list[tuple[int, float]],
        query: str,
        id: str | int
    ) -> MinimalSearchResults:
        """Build the search result for the selected chunks.

        Args:
            chunk_ids: (chunk_id, score) pairs, best first.
            query: Question that was searched.
            id: Identifier of the question.

        Returns:
            The question with the location of each retrieved chunk.
        """
        retrieved_sources: list[Any] = [
            {
                "file_path": self.chunks[id]["path"],
                "first_character_index": self.chunks[id]["start_offset"],
                "last_character_index": self.chunks[id]["end_offset"]

            }
            for id, score in chunk_ids
        ]
        return MinimalSearchResults(
            question_id=str(id),
            question=query,
            retrieved_sources=retrieved_sources)

    def _retrieve_k_chunks(
        self, query: str, id: str | int, k: int
    ) -> MinimalSearchResults:

        """Score chunks for one query and keep the k best.

        Args:
            query: Question to search.
            id: Identifier of the question.
            k: Maximum number of chunks to return.

        Returns:
            The search result for this question.
        """
        chunks_score: defaultdict[int, float] = defaultdict(int)

        avgld = self.indexes["avg_len"]
        k1 = 1.5
        b = 0.75

        query_tokens = BM25._splitter(query)
        for token in query_tokens:
            # do bm25 formula
            if token not in self.indexes["tokens"]:
                continue

            idf = self.indexes["idfs"][token]

            for chunk_id, tf in self.indexes["tokens"][token]:
                doc_len = self.indexes["lenghts"][chunk_id]
                chunks_score[chunk_id] += idf * (
                    (tf * (k1 + 1)) / (tf + k1 * (1 - b + (
                        b * doc_len / avgld))))

        # select best k
        chunk_ids = sorted(
            chunks_score.items(), key=lambda x: x[1], reverse=True)[:k]

        return self._get_chunks_details(chunk_ids, query, id)

    def search(
        self, queries: list[str], ids: list[Any], k: int
    ) -> list[MinimalSearchResults]:

        # score chunks using bm25 (loads chunks + indexing,
        # socre them using a dictioinary, sort the dictionary)
        # return best k
        """Run BM25 retrieval for several queries.

        Args:
            queries: Questions to search.
            ids: Question identifiers, in the same order as queries.
            k: Maximum number of chunks per question.

        Returns:
            One search result per query.
        """
        search_results: list[MinimalSearchResults] = []

        for query, id in zip(queries, ids):
            search_results.append(
                self._retrieve_k_chunks(query, id, k)
            )

        return search_results
