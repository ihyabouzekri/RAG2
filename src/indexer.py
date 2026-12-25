"""Ingestion: file discovery, chunking and BM25 indexing."""

from pathlib import Path
from collections import defaultdict, Counter
from typing import Any
import json
import re
import math
from .io_manager import IOManager
from tqdm import tqdm


class Indexer:

    """Chunk the corpus and build its inverted index."""

    STOPWORDS = {
        "a", "an", "the",
        "and", "or", "but", "if", "so", "than", "then", "because", "as",
        "while", "of", "at", "by", "for", "with", "about", "into",
        "through", "during", "before", "after", "above", "below",
        "to", "from", "up", "down", "in",
        "out", "on", "off", "over", "under", "between", "against",
        "i", "me", "my", "we", "our", "you", "your", "he", "him", "his", "she",
        "her", "it", "its", "they", "them", "their",
        "this", "that", "these", "those",
        "what", "which", "who", "whom", "when", "where", "why", "how",
        "am", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "having", "do", "does", "did", "doing",
        "can", "could", "will", "would", "shall", "should", "may", "might",
        "must", "there", "here", "again", "further", "once",
        "all", "any", "both", "each", "few", "more", "most", "other", "some",
        "such", "no", "nor", "not", "only", "own", "same",
        "too", "very", "just"
        }

    def __init__(self, chunk_size: int) -> None:
        """Set the data paths and the chunking parameters.

        Args:
            chunk_size: Maximum number of characters per chunk.
        """
        self.corpus_path = "data/raw"
        self.chunks_path = "data/processed/chunks.json"
        self.indexes = "data/processed/indexes.json"
        self.chunk_size = chunk_size
        self.chunk_id = 0

    def chunk_text(self, file: Path) -> list[dict[str, Any]]:
        """Cut a file into consecutive fixed-size chunks.

        Args:
            file: File to chunk.

        Returns:
            The chunks of the file.
        """
        content = IOManager.read_file(file)

        chunks = []
        start = 0

        while True:
            end = min(start + self.chunk_size, len(content))

            chunks.append(
                {
                    "chunk_id": self.chunk_id,
                    "path": str(file),
                    "start_offset": start,
                    "end_offset": end - 1 if end > 0 else 0,
                    "content": f"{str(file)}\n" + content[start:end]
                }
            )

            start = end
            self.chunk_id += 1

            if end == len(content):
                break

        return chunks

    def extract_tokens(self, content: str) -> list[str]:
        """Split content into lowercase word tokens.

        Args:
            content: Text to tokenize.

        Returns:
            The list of tokens.
        """
        tokens = re.findall(r'[a-z0-9]+', content.lower())
        stop_words_found = Indexer.STOPWORDS.intersection(tokens)

        clean_tokens = [t for t in tokens if t not in stop_words_found]

        return clean_tokens

    def chunk_code(
        self, file: Path, seperator: tuple[str, str, str]
    ) -> list[dict[str, Any]]:
        """Chunk a code file, preferring to cut at separators.

        Args:
            file: File to chunk.
            seperator: Three separators, tried in order of priority.

        Returns:
            The chunks of the file.
        """
        content = IOManager.read_file(file)

        chunks = []
        start = 0

        while True:
            end = min(start + self.chunk_size, len(content))

            if end == len(content):
                chunks.append(
                    {
                        "chunk_id": self.chunk_id,
                        "path": str(file),
                        "start_offset": start,
                        "end_offset": end - 1 if end > 0 else 0,
                        "content": f"{str(file)}\n" + content[start:end]
                    }
                )
                self.chunk_id += 1
                break

            split = content.rfind(seperator[0], start, end)
            if split == -1 or split == start:
                split = content.rfind(seperator[1], start, end)
            if split == -1 or split == start:
                split = content.rfind(seperator[2], start, end)

            if split != -1 and split != start:
                end = split

            chunks.append(
                {
                    "chunk_id": self.chunk_id,
                    "path": str(file),
                    "start_offset": start,
                    "end_offset": end - 1,
                    "content": f"{str(file)}\n" + content[start:end]
                }
            )
            start = end
            self.chunk_id += 1

        return chunks

    def extract_files(self) -> None:
        """Collect the .txt, .md and .py files of the corpus.

        Raises:
            ValueError: If no matching file is found.
        """
        repo_path = Path(self.corpus_path)

        valid_files: list[Path] = []
        for file in tqdm(repo_path.rglob('*'), desc="Extract valid files",
                         unit="file"):
            if file.suffix in ('.txt', '.md', '.py'):
                valid_files.append(file)

        if not valid_files:
            raise ValueError("no files to chunk")

        self.valid_files = valid_files

    def prepare_chunks(self) -> None:
        """Chunk every collected file and save the chunks."""
        chunks: list[dict[str, Any]] = []

        for file in tqdm(self.valid_files, desc="Prepare chunks"):
            if file.is_file():
                if file.suffix in (".txt", ".md"):
                    chunks.extend(self.chunk_text(file))
                elif file.suffix == ".py":
                    chunks.extend(self.chunk_code(file, (
                        "\n    def ", "\nclass ", "\ndef ")))

        # dump chunks
        self.chunks = chunks
        self._save_data(self.chunks, self.chunks_path)

    def _save_data(self, obj: Any, path: str) -> None:

        """Write an object to a JSON file, creating parent folders.

        Args:
            obj: JSON-serializable object.
            path: Destination file.
        """
        Path(path).parents[0].mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(obj, f, indent=4)

    def index_chunks(self) -> None:
        """Build and save the inverted index, IDFs and chunk lengths.
        using idf formula math.log((N - df + 0.5) / (df + 0.5) + 1)
        where N is total number of chunks"""

        self.inverted_index: dict[str, Any] = {
            "tokens": defaultdict(list),
            "idfs": {},
            "lenghts": [],
            "avg_len": 0
        }

        for chunk in tqdm(self.chunks, desc="Build index"):
            tokens = self.extract_tokens(chunk["content"])

            counted_tokens = Counter(tokens)

            self.inverted_index["lenghts"].append(len(tokens))
            self.inverted_index["avg_len"] += len(tokens)

            # add tf
            for token, tf in counted_tokens.items():
                self.inverted_index["tokens"][token].append(
                    (chunk["chunk_id"], tf))

        # calculate idfs
        N = self.chunk_id
        for token in self.inverted_index["tokens"]:
            df = len(self.inverted_index["tokens"][token])
            self.inverted_index["idfs"][token] = math.log(
                (N - df + 0.5) / (df + 0.5) + 1)

        self.inverted_index["avg_len"] /= self.chunk_id
        self._save_data(self.inverted_index, self.indexes)
