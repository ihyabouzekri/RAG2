from .data_models import MinimalSearchResults, Chunks, Indexes
import re
from collections import defaultdict
from pydantic import ValidationError
from .parser import IOManager

# scores[chunk_id] += idf * (
#                    (tf * (k1 + 1)) / (tf + k1 * (1 - b + (b * doc_len / avgld))))

class BM25():
    def __init__(self):
        try:    
            self.chunks = IOManager.load_data("data/processed/chunks.json")
            Chunks(chunks=self.chunks)
        except ValidationError as e:
            print("Error while Validating Chunks:")
            for err in e.errors():
                print(f"{err['loc']}: {err['msg']}")
        try:
            self.indexes = IOManager.load_data("data/processed/indexes.json")
            Indexes(**self.indexes)
        except ValidationError as e:
            print("Error while Validating indexing:")
            for err in e.errors():
                print(f"{err['loc']}: {err['msg']}")


    @staticmethod
    def _splitter(query: str):
        return re.findall(r'\w+', query.lower())

    def _get_chunks_details(self, chunk_ids, query, id) -> MinimalSearchResults:
        retrieved_sources = [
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

    def _retrieve_k_chunks(self, query, id, k) -> MinimalSearchResults:

        chunks_score = defaultdict(int)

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
                    (tf * (k1 + 1)) / (tf + k1 * (1 - b + (b * doc_len / avgld))))

        
        # select best k
        chunk_ids = sorted(chunks_score.items(), key=lambda x:x[1], reverse=True)[:k]

        return self._get_chunks_details(chunk_ids, query, id)


    def search(self, queries: list[str], ids: list[str], k) -> list[MinimalSearchResults]:

        # score chunks using bm25 (loads chunks + indexing, socre them using a dictioinary, sort the dictionary)
        # return best k
        search_results = []

        for query, id in zip(queries, ids):
            search_results.append(
                self._retrieve_k_chunks(query, id, k)
            )

        return search_results

