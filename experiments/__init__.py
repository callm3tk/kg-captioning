"""Shared CLI paths for K1 evaluations."""
import argparse
from pathlib import Path

from kg_captioning import ROOT


def evaluation_paths(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--runs", type=Path, default=ROOT / "data/processed/k1")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/k1")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    return args.runs, args.output
