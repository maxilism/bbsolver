"""Console entry point for bbsolver."""

from .cli import main


def search_case(case):
    """Keep the old multiprocessing entry point importable."""
    from .cli.synthesis import search_case as search

    return search(case)


if __name__ == "__main__":
    main()
