"""Command-line interface of the RAG system."""

try:
    import fire
    from .exceptions import ParsingError
    from .engine import Engine
except KeyboardInterrupt:
    print(f"Interrupted by user")
    exit(1)


if __name__ == "__main__":
    try:
        fire.Fire(Engine)
    except (ParsingError, Exception, KeyboardInterrupt) as e:
        print(f"Error: {e}")

# validate inputs of fire and True false inputs as ints
