"""VitraPulse ECG review platform."""

from argparse import ArgumentParser
from importlib.metadata import version


def main() -> None:
    """Run the VitraPulse package entry point."""
    parser = ArgumentParser(prog="vitrapulse", description=__doc__)
    parser.add_argument("--version", action="version", version=version("vitrapulse"))
    parser.parse_args()
