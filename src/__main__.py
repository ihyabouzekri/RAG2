"""Command-line interface of the RAG system."""

from .indexer import Indexer
from .data_models import (RagDataset, StudentSearchResults,
                          MinimalSearchResults, StudentSearchResultsAndAnswer,
                          MinimalAnswer, MinimalSource,
                          AnsweredQuestion)
import fire
from typing import Any
from .bm25 import BM25
from .model import AnswerGenerator
from .io_manager import IOManager
from .exceptions import ParsingError


class Engine:

    """Commands to index, search, answer and evaluate."""

    @staticmethod
    def _build_prompt(question: str,
                      retrieved_sources: list[MinimalSource]) -> str:
        """Build the model prompt from the retrieved sources.

        Args:
            question: Question to answer.
            retrieved_sources: Spans to use as context.

        Returns:
            The prompt.
        """
        context: Any = []

        for source in retrieved_sources:
            with open(source.file_path, "r", encoding="utf-8") as f:
                start_offset = source.first_character_index
                end_offset = source.last_character_index
                content = f.read()[start_offset:end_offset]
            context.append(content)

        context = "\n\n".join(context)

        return f"context:\n{context}\n\nquestion:\n{question}\n\nanwser:"

    # List[MinimalSearchResults]
        # question_id: str
        # question: str
        # retrieved_sources: List[MinimalSource]
    def _answer_generator(self,
                          search_results: list[MinimalSearchResults]
                          ) -> list[MinimalAnswer]:
        """Generate an answer for each search result.

        self.model must be loaded before calling this method.

        Args:
            search_results: Questions with their retrieved sources.

        Returns:
            The search results completed with answers.
        """
        minimal_answers = []
        for search in search_results:
            # extract context from links + build the prompt
            prompt = self._build_prompt(
                search.question, search.retrieved_sources)
            # run model
            answer = self.model.genrate_answer(prompt)
            # create MinimalAnswer + append it to the list
            minimal_answers.append(
                MinimalAnswer(
                    question_id=search.question_id,
                    question=search.question,
                    retrieved_sources=search.retrieved_sources,
                    answer=answer
                )
            )

        return minimal_answers

    # ingestion + chunking + indexing
    def index(self, max_chunk_size: int = 2000) -> str:
        # chunk
        # index (save indexes, dictionary: tokens, avgleng, lenghts, idfs)
        """Ingest, chunk and index the corpus.

        Args:
            max_chunk_size: Maximum number of characters per chunk.

        Returns:
            A confirmation message.
        """
        indexer = Indexer(IOManager.is_size_valid(max_chunk_size))
        indexer.extract_files()
        indexer.prepare_chunks()
        indexer.index_chunks()
        return "Ingestion complete! Indices saved under data/processed/"

    # seach and search dataset
    def search(self, query: str, k: int) -> str:
        """Retrieve the best sources for one query.

        Args:
            query: Question to search.
            k: Number of sources to retrieve.

        Returns:
            One source per line, or a warning if none matches.
        """
        IOManager.is_query_valid(query)
        IOManager.is_k_valid(k)

        bm25 = BM25()
        search_result = bm25.search([query], [0], k)[0].retrieved_sources
        if not search_result:
            return "Warning: No relevant docs foudn for your query"
        retrieved_sources = [
            f"{source.file_path} "
            f"[{source.first_character_index}:{source.last_character_index}]"
            for source in search_result
        ]
        return "\n".join(retrieved_sources)

    # should handle RAG dataset (validate using the model provided)
    def search_dataset(self,
                       dataset_path: str, k: int, save_directory: str) -> str:
        # load data from path
        # extract queries + ids
        # run bm25 search
        # save result to save_directory
        """Run retrieval on a dataset and save the results.

        Args:
            dataset_path: JSON file of questions.
            k: Number of sources per question.
            save_directory: Output directory.

        Returns:
            A message with the saved file path.
        """
        IOManager.is_file_valid(dataset_path)
        IOManager.is_k_valid(k)
        IOManager.is_dir_valid(save_directory)

        raw_data = IOManager.load_data(dataset_path)
        data = RagDataset(**raw_data)
        queries, ids = IOManager.extract_queries_ids(data)
        bm25 = BM25()
        search_results = bm25.search(queries, ids, k)
        save_file = IOManager.save_data(
            StudentSearchResults(search_results=search_results, k=k),
            save_directory, dataset_path
            )

        return f"Saved student_search_results to {save_file}"

    # answer (query + context) get MinimalAnswer
    def answer(self, query: str, k: int) -> str:
        # retrieve context (search chunks)
        # augment (build the prompt using the retrieved context)
        # run llm and extract answer
        # save it in MinimalAnswer
        """Answer one query using retrieved context.

        Args:
            query: Question to answer.
            k: Number of sources to retrieve.

        Returns:
            The query, its sources and the answer.
        """
        IOManager.is_query_valid(query)
        IOManager.is_k_valid(k)

        bm25 = BM25()
        self.model = AnswerGenerator()
        search_result = bm25.search([query], [0], k)
        answer = self._answer_generator(search_result)[0]

        retrieved_sources = [
            f"{source.file_path}"
            f" [{source.first_character_index}:{source.last_character_index}]"
            for source in search_result[0].retrieved_sources
        ]

        sources = '\n'.join(retrieved_sources)
        return (f"# Query: {query}\n\n# Sources: \n{sources}\n\n"
                f"# Answer: {answer.answer}")

    # extract search results from: StudentSearchResults
    def answer_dataset(self,
                       student_search_results_path: str,
                       save_directory: str) -> str:
        # extract search_results from StudentSearchResults
        # call self._answer_generator()
        # save its return value to save_directory
        """Generate answers for saved search results.

        Args:
            student_search_results_path: JSON file of search results.
            save_directory: Output directory.

        Returns:
            A message with the saved file path.
        """
        IOManager.is_file_valid(student_search_results_path)
        IOManager.is_dir_valid(save_directory)

        self.model = AnswerGenerator()
        student_search_results = IOManager.load_data(
            student_search_results_path)
        student_search_results = StudentSearchResults(**student_search_results)
        answers = self._answer_generator(student_search_results.search_results)
        save_file = IOManager.save_data(
            StudentSearchResultsAndAnswer(
                search_results=answers, k=student_search_results.k),
            save_directory, student_search_results_path
            )

        return f"Saved student_search_results to {save_file}"

    def evaluate(
        self, student_search_results_path: str, dataset_path: str
    ) -> str:

        """Compute recall@k of search results against the ground truth.

        Args:
            student_search_results_path: JSON file of search results.
            dataset_path: JSON file of answered questions.

        Returns:
            One recall line per evaluated k.
        """
        IOManager.is_file_valid(student_search_results_path)
        IOManager.is_file_valid(dataset_path)

        student_search_results = IOManager.load_data(
            student_search_results_path)
        student_search_results = IOManager.validate_student_search(
            student_search_results)

        ground_truth = IOManager.load_data(dataset_path)
        ground_truth = IOManager.validate_ground_truth(ground_truth)

        print(f"Total number of questions: {len(ground_truth.rag_questions)}")
        print("Total number of questions with student sources: "
              f"{len(student_search_results.search_results)}")

        recall_k = [
            k for k in [1, 3, 5, 10] if k < student_search_results.k
        ]
        recall_k.append(student_search_results.k)

        result: list[str] = []

        for k in recall_k:
            result.append(
                self._calculate_recall(
                    student_search_results.search_results,
                    ground_truth.rag_questions, k))

        str_result = "\n".join(result)
        print("\nEvaluation Results")
        print("======================")
        return str_result

    def _calculate_recall(self,
                          student_search_results: list[MinimalSearchResults],
                          ground_truth: list[AnsweredQuestion], k: int) -> str:
        """Compute recall@k against the first source of each question.

        A source counts if it is in the same file and its IoU is above 0.05.

        Args:
            student_search_results: Retrieved sources per question.
            ground_truth: Reference questions, in the same order.
            k: Number of retrieved sources considered.

        Returns:
            The formatted recall line.
        """
        total_quest = len(student_search_results)
        correct_retrieves = 0
        for search, truth in zip(student_search_results, ground_truth):
            # to skip mismatch questions
            checks = [truth.question_id != search.question_id,
                      truth.question != search.question]
            if any(checks):
                continue

            # IoU:
            tru_start = truth.sources[0].first_character_index
            tru_end = truth.sources[0].last_character_index

            # compare source.retrieved_sources[:k] against truth.sources[0]
            for source in search.retrieved_sources[:k]:

                if source.file_path != truth.sources[0].file_path:
                    continue

                src_start = source.first_character_index
                src_end = source.last_character_index

                inter = min(src_end, tru_end) - max(src_start, tru_start)

                if inter <= 0:
                    continue

                union = (src_end - src_start) + (tru_end - tru_start) - inter

                if inter / union > 0.05:
                    correct_retrieves += 1
                    break

        result = correct_retrieves / total_quest
        return f"Recall@{k}: {result:.2f} ({(result * 100):.1f}%)"

    # EXTRACT THE GROUND TRUTH START, END
        # loop on retrieved sources for each right answer +1
        # each search obj:
        #   question_id: str
        #   question: str
        #   retrieved_sources: List[MinimalSource]
        # each truth obj: sources (which is only [0]: source that has path,
        # start end) question id + question


if __name__ == "__main__":
    try:
        fire.Fire(Engine)
    except (ParsingError, Exception, KeyboardInterrupt) as e:
        print(f"Error: {e}")

# data should be validated after index before using it to search
# docstrings + typehints
# add tqdm to loading
# handle context window limit
# validate inputs of fire and True false inputs as ints

# things to check
# check if the corpus exist and if its not empty, if its empty or if index is
# done then files doesnt exist
