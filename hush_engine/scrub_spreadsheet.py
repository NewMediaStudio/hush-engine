#!/usr/bin/env python3
"""
CLI tool for scrubbing spreadsheets (CSV, TSV, XLSX)
Usage: python -m hush_engine.scrub_spreadsheet <input_file> [output_file]
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Optional

from . import spreadsheet
from .detectors import PIIDetector


class SpreadsheetScrubber:
    """Removes private values from spreadsheet files."""

    def __init__(self, sample_size: Optional[int] = None, confidence_threshold: Optional[float] = None):
        """Both arguments are accepted for older callers and ignored: every cell
        is checked now, and thresholds come from the detection settings."""
        self.detector = PIIDetector()

    def scrub_file(self, input_path: str, output_path: str = None, preserve_formatting: bool = True) -> Dict:
        source = Path(input_path)
        output_path = output_path or str(source.with_name(f"{source.stem}_scrubbed{source.suffix}"))
        return spreadsheet.scrub(input_path, output_path, self.detector)


def main():
    parser = argparse.ArgumentParser(description="Remove private values from spreadsheets (CSV, TSV, XLSX)")
    parser.add_argument("input", help="spreadsheet file")
    parser.add_argument("output", nargs="?", help="output file (default: <input>_scrubbed)")
    args = parser.parse_args()
    if not Path(args.input).exists():
        print(f"Error: Input file not found: {args.input}", file=sys.stderr)
        return 1
    try:
        result = SpreadsheetScrubber().scrub_file(args.input, args.output)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    for column, info in result["column_analysis"].items():
        amount = "whole column" if info["cells"] is None else f"{len(info['cells'])} cells"
        print(f"  {column}: {', '.join(info['entity_types'])} ({amount})")
    for warning in result["warnings"]:
        print(f"  Note: {warning}")
    print(f"Changed {result['cells_changed']} cells in {result['sheets']} sheet(s). Saved to {result['output']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
