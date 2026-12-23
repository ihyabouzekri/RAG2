"""Input validation and JSON reading and writing."""

from .exceptions import ParsingError
from typing import Any
import json
from pathlib import Path
from .data_models import (AnsweredDataset, StudentSearchResults,
                          StudentSearchResultsAndAnswer, RagDataset)
from pydantic import ValidationError


class IOManager():

    """Static helpers for validating inputs and handling files."""

    @staticmethod
    def is_size_valid(size: int) -> int:

        """Check the maximum chunk size.

        Args:
            max_chunk_size: Requested size in characters.

        Returns:
            The size, or 2000 if it is negative or above 2000.

        Raises:
            ParsingError: If the value is not an integer.
        """
        if not isinstance(size, int) or isinstance(size, bool):
            raise ParsingError("max_chunk_size should be a positive Interger")

        if size > 2000 or size < 100:
            print("Max_chunk_size is reset to 2000, MIN is 100")
            return 2000

        return size

    @staticmethod
    def is_k_valid(k: int) -> None:

        """Check that k is a non-negative integer.

        Args:
            k: Number of results requested.

        Raises:
            ParsingError: If k is not an integer or is negative.
        """
        if not isinstance(k, int) or isinstance(k, bool) or k < 0:
            raise ParsingError("k should be a positive integer")

        if k > 15:
            raise ParsingError("k should not be greater than 15")

    @staticmethod
    def is_query_valid(query: str) -> None:

        """Check that the query is a non-empty string.

        Args:
            query: Question to check.

        Raises:
            ParsingError: If the query is invalid.
        """
        if not isinstance(query, str) or not query.strip():
            raise ParsingError("query should be a valid question (string)")

    @staticmethod
    def is_file_valid(file_path: str) -> None:

        """Check that the path is an existing .json file.

        Args:
            file_path: Path to check.

        Raises:
            ParsingError: If the path is not a JSON file.
        """
        path = Path(str(file_path))
        if not path.is_file() or path.suffix != ".json":
            raise ParsingError(f"invalid file ({file_path})")

    @staticmethod
    def is_dir_valid(dir_path: str) -> None:

        """Create the directory if it does not exist.

        Args:
            dir_path: Directory path.

        Raises:
            ParsingError: If the directory cannot be created.
        """
        try:
            path = Path(str(dir_path))
            path.mkdir(parents=True, exist_ok=True)
        except (OSError, ValueError):
            raise ParsingError(f"failed to create directory: {dir_path}")

    @staticmethod
    def read_file(file: str | Path) -> str:
        """Read the text content of a file.

        Args:
            file: Path of the file.

        Returns:
            The file content.

        Raises:
            OSError: If the file cannot be read.
        """
        try:
            with open(file, "r") as f:
                return f.read()
        except OSError:
            raise OSError(f"Something went wrong reading data from {file}")

    @staticmethod
    def load_data(file: str) -> Any:
        """Load a JSON file.

        Args:
            file: Path of the file.

        Returns:
            The decoded data.

        Raises:
            ParsingError: If the JSON is malformed.
            OSError: If the file cannot be read.
        """
        try:
            return json.loads(IOManager.read_file(file))
        except json.decoder.JSONDecodeError:
            raise ParsingError(
                f"Json Syntax error while loading data from {file}")

    @staticmethod
    def save_data(
                  model_data: (StudentSearchResults |
                               StudentSearchResultsAndAnswer),
                  save_path: str, data_path: str) -> str:

        """Save results as JSON, named after the input file.

        Args:
            model_data: Results to save.
            save_path: Output directory.
            data_path: Input file whose name is reused.

        Returns:
            The path of the saved file.

        Raises:
            OSError: If the file cannot be written.
        """
        save_file = Path(str(save_path)) / Path(
            f"{(Path(str(data_path)).stem)}.json")
        data_to_save = model_data.model_dump()

        try:
            with open(save_file, "w") as f:
                json.dump(data_to_save, f, indent=4)
        except OSError:
            raise OSError(
                "Error: something went wrong when trying to save data to file")
        return str(save_file)

    @staticmethod
    def validate_student_search(student_search_results: dict
                                ) -> StudentSearchResults:
        """Validate loaded student search results.

        Args:
            student_search_results: Data decoded from JSON.

        Returns:
            The validated model.

        Raises:
            ValueError: If the data does not match the model.
        """
        try:
            student_search_results = StudentSearchResults(
                **student_search_results)
        except ValidationError:
            raise ValueError("invalid data from student search results")

        return student_search_results

    @staticmethod
    def validate_ground_truth(ground_truth: dict) -> AnsweredDataset:
        """Validate a loaded ground truth dataset.

        Args:
            ground_truth: Data decoded from JSON.

        Returns:
            The validated model.

        Raises:
            ValueError: If the data does not match the model.
        """
        try:
            ground_truth = AnsweredDataset(**ground_truth)
        except ValidationError:
            raise ValueError("invalid data from ground truth file provided")

        return ground_truth

    @staticmethod
    def extract_queries_ids(data: RagDataset) -> tuple[list[str], list[str]]:
        """Extract the non-empty questions and their identifiers.

        Args:
            data: Dataset of questions.

        Returns:
            The queries and their ids, in the same order.
        """
        queries = []
        ids = []

        for source in data.rag_questions:
            if source.question.strip():
                queries.append(source.question)
                ids.append(source.question_id)
            else:
                print(
                    f"An invalid query was skipped, ID: {source.question_id}")
        return (queries, ids)
