"""Command-line interface of the RAG system."""

try:
    import fire
    from .exceptions import ParsingError
    from .engine import Engine
except KeyboardInterrupt:
    print("Error: Interrupted by user")
    exit(1)


if __name__ == "__main__":
    try:
        fire.Fire(Engine)
    except (ParsingError, Exception) as e:
        print(f"Error: {e}")
    except KeyboardInterrupt:
        print("Error: Interrupted by user")
