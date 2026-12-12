from src.indexer import Indexer
from src.data_models import (RagDataset, StudentSearchResults, MinimalSearchResults,
                             MinimalAnswer, MinimalSource, StudentSearchResultsAndAnswer,
                             AnsweredDataset, AnsweredQuestion)
import fire
import json
from src.bm25 import BM25
from pathlib import Path
from src.model import AnswerGenerator


class Engine:

    @staticmethod
    def _load_date(path):
         with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _extract_queries_ids(data: RagDataset):
        queries = []
        ids = []

        for source in data.rag_questions:
            queries.append(source.question)
            ids.append(source.question_id)
        return (queries, ids)

    @staticmethod
    def _save_data(data: StudentSearchResults | StudentSearchResultsAndAnswer, save_path, data_path):
        save_file = Path(save_path) / Path(f"{(Path(data_path).stem)}.json")

        Path(save_path).mkdir(parents=True, exist_ok=True)

        with open(save_file, "w", encoding="utf-8") as f:
            data = data.model_dump()
            json.dump(data, f, indent=4)
        return save_file

    @staticmethod
    def _build_prompt(question: str, retrieved_sources: list[MinimalSource]) -> str:
        context = []

        for source in retrieved_sources:
            with open(source.file_path, "r", encoding="utf-8") as f:
                content  = f.read()[source.first_character_index:source.last_character_index]
            context.append(content)

        context = "\n\n".join(context)

        return f"context:\n{context}\n\nquestion:\n{question}\n\nanwser:"

    # List[MinimalSearchResults]
        # question_id: str
        # question: str
        # retrieved_sources: List[MinimalSource]
    def _answer_generator(self, search_results: list[MinimalSearchResults]) -> list[MinimalAnswer]:
        minimal_answers = []
        for search in search_results:
            # extract context from links + build the prompt
            prompt = self._build_prompt(search.question, search.retrieved_sources)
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
    def index(self, chunk_size: int = 2000) -> str:
        # chunk
        # index (save indexes, dictionary: tokens(dict: term and list of indexes and tf), avgleng, lenghts, idfs)
        indexer = Indexer(chunk_size)
        indexer.extract_files()
        indexer.prepare_chunks()
        indexer.index_chunks()
        return "Ingestion complete! Indices saved under data/processed/"

    # seach and search dataset
    def search(self, query, k) -> str:
        bm25 = BM25()
        search_result = bm25.search([query], [0], k)[0].retrieved_sources
        retrieved_sources = [
            f"{source.file_path} [{source.first_character_index}:{source.last_character_index}]"
            for source in search_result
        ]
        return "\n".join(retrieved_sources)

    # should handle RAG dataset (validate using the model provided)
    def search_dataset(self, dataset_path: str, k: int, save_dir: str) -> str:
        # load data from path
        # extract queries + ids
        # run bm25 search
        # save result to save_dir
        raw_data = self._load_date(dataset_path)
        data = RagDataset(**raw_data)
        queries, ids = self._extract_queries_ids(data)
        bm25 = BM25()
        search_results = bm25.search(queries, ids, k)
        save_file = self._save_data(
            StudentSearchResults(search_results=search_results, k=k), save_dir, dataset_path
            )

        return f"Saved student_search_results to {save_file}"

    # answer (query + context) get MinimalAnswer
    def answer(self, query, k) -> str:
        # retrieve context (search chunks)
        # augment (build the prompt using the retrieved context)
        # run llm and extract answer
        # save it in MinimalAnswer
        self.model = AnswerGenerator()
        bm25 = BM25()
        search_result = bm25.search([query], [0], k)
        answer = self._answer_generator(search_result)[0]

        retrieved_sources = [
            f"{source.file_path} [{source.first_character_index}:{source.last_character_index}]"
            for source in search_result[0].retrieved_sources
        ]

        return f"# Query: {query}\n\n# Sources: \n{'\n'.join(retrieved_sources)}\n\n # Answer: {answer.answer}"

    # extract search results from: StudentSearchResults 
    def answer_dataset(self, student_search_results_path: str, save_directory: str) -> str:
        # extract search_results from StudentSearchResults
        # call self._answer_generator()
        # save its return value to save_directory
        self.model = AnswerGenerator()
        student_search_results = Engine._load_date(student_search_results_path)
        student_search_results = StudentSearchResults(**student_search_results)
        answers = self._answer_generator(student_search_results.search_results)
        save_file = self._save_data(
            StudentSearchResultsAndAnswer(search_results=answers, k=student_search_results.k),
            save_directory, student_search_results_path
            )

        return f"Saved student_search_results to {save_file}"
        
    def evaluate(self, student_search_results_path, dataset_path) -> str:

        student_search_results = Engine._load_date(student_search_results_path)
        student_search_results = StudentSearchResults(**student_search_results)
        print("Student data is valid: True")

        ground_truth = Engine._load_date(dataset_path)
        ground_truth = AnsweredDataset(**ground_truth)
        print(f"Total number of questions: {len(ground_truth.rag_questions)}")
        print(f"Total number of questions with student sources: {len(student_search_results.search_results)}")

        recall_k = [
            k for k in [1, 3, 5, 10] if k < student_search_results.k
        ]
        recall_k.append(student_search_results.k)

        result = []

        for k in recall_k:
            result.append(
                self._calulate_recall(student_search_results.search_results, ground_truth.rag_questions, k))

        result = "\n".join(result)
        print("Evaluation Results")
        print("======================")
        return result

    def _calculate_recall(self, student_search_results: list[MinimalSearchResults],
                          ground_truth: list[AnsweredQuestion], k: int) -> str:
        total_quest = len(student_search_results)
        correct_retrieves = 0
        for search, truth in zip(student_search_results, ground_truth):
            # to skip mismatch questions
            if truth.question_id != search.question_id or truth.question != search.question:
                continue

            # IoU:
            tru_start = truth.sources[0].first_character_index
            tru_end = truth.sources[0].last_character_index

            # do your math here
            # compare source.retrieved_sources[:k] against truth.sources[0]
            for source in search.retrieved_sources[:k]:
                # compare source against thruth paths then if there is intersection of union
                if source.file_path != truth.sources[0]:
                    continue

                source_start = source.first_character_index
                source_end = source.last_character_index

                # compare them here?


        result = correct_retrieves / total_quest
        return f"Recall@{k}: {result} ({result * 100}%)"

            
    # EXTRACT THE GROUND TRUTH START, END
        # loop on retrieved sources for each right answer +1 at the end answer/total * 100 + %
        # each search obj:
        #   question_id: str
        #   question: str
        #   retrieved_sources: List[MinimalSource]
        # each truth obj: sources (which is only [0]: source that has path, start end) question id + question


def main():
    fire.Fire(Engine)


if __name__ == "__main__":
    
    main()

# data should be validated after index before using it to search
# file errors should be handled + keyboardinterupt
# docstrings + typehints
# add tqdm to loading
# handle context window limit
# validate inputs of fire and True false inputs as ints

# things to check
# check if the corpus exist and if its not empty, if its empty or if index is done then files doesnt exist
