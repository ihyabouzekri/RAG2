"""Custom exceptions of the project."""


class ParsingError(Exception):
    """Raised when an input or a data file is invalid."""
    def __init__(self, message: str) -> None:
        """Create the error.

        Args:
            message: Description of what went wrong.
        """
        super().__init__(f"{message}")
