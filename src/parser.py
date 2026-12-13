from .exceptions import ParsingError
from typing import Any
import json
from pathlib import Path
from .data_models import AnsweredDataset, StudentSearchResults, StudentSearchResultsAndAnswer
from pydantic import ValidationError

class IOManager():

    @staticmethod
    def is_size_valid(max_chunk_size: int) -> int:
        
        if not isinstance(max_chunk_size, int) or isinstance(max_chunk_size, bool):
            raise ParsingError("max_chunk_size should be a positive Interger")
        
        if max_chunk_size > 2000 or max_chunk_size < 0:
            print("Max_chunk_size is reset to 2000")
            return 2000

        return max_chunk_size

    @staticmethod
    def is_k_valid(k: int) -> None:
        
        if not isinstance(k, int) or isinstance(k, bool) or k < 0:
            raise ParsingError(f"k should be a positive integer")

    @staticmethod
    def is_query_valid(query: str) -> None:
        
        if not isinstance(query, str) or not query.strip():
            raise ParsingError(f"query should be a valid question (string)")

    @staticmethod
    def is_file_valid(file_path: str) -> None:

        path = Path(str(file_path))
        if not path.is_file() or path.suffix != ".json":
            raise ParsingError(f"invalid file ({file_path})")
        

    @staticmethod
    def is_dir_valid(dir_path: str) -> None:
        
        try:
            path = Path(str(dir_path))
            path.mkdir(parents=True, exist_ok=True)
        except (OSError, ValueError):
            raise ParsingError(f"failed to create directory: {dir_path}")

    @staticmethod
    def read_file(file: str) -> str:
        try:
            with open(file, "r") as f:
                return f.read()
        except OSError:
            raise OSError(f"Something went wrong reading data from {file}")

    @staticmethod
    def load_data(file: str) -> Any:
        try:
            return json.loads(IOManager.read_file(file))
        except json.decoder.JSONDecodeError:
            raise ParsingError(f"Json Syntax error while loading data from {file}")

    @staticmethod
    def save_data(model_data: StudentSearchResults | StudentSearchResultsAndAnswer, save_path: str, data_path: str) -> str:

        save_file = Path(str(save_path)) / Path(f"{(Path(str(data_path)).stem)}.json")
        data_to_save = model_data.model_dump()

        try:
            with open(save_file, "w") as f:
                json.dump(data_to_save, f, indent=4)
        except OSError:
            raise OSError("Error: something went wrong when trying to save data to file")
        return str(save_file)

    @staticmethod
    def validate_student_search(student_search_results: dict) -> StudentSearchResults:
        try:    
            student_search_results = StudentSearchResults(**student_search_results)
        except ValidationError:
            raise ValueError(f"invalid data from student search results")

        return student_search_results

    @staticmethod
    def validate_ground_truth(ground_truth: dict) -> AnsweredDataset:
        try:    
            ground_truth = AnsweredDataset(**ground_truth)
        except ValidationError:
            raise ValueError(f"invalid data from ground truth file provided")

        return ground_truth