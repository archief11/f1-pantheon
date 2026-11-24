"""Command-line entry point for F1 Pantheon."""

import argparse

from pantheon import __version__


def main():
    parser = argparse.ArgumentParser(
        prog="pantheon",
        description="F1 Pantheon Bayesian driver rankings",
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"F1 Pantheon {__version__}",
    )

    parser.parse_args()
    parser.print_help()


if __name__ == "__main__":
    main()