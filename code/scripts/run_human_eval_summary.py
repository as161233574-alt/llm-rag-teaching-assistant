from __future__ import annotations

import argparse
import json
from pathlib import Path

from ta_assistant.programming_experiment_suite import summarize_human_eval


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize filled human evaluation scores.")
    parser.add_argument("--filled-csv", required=True, help="Path to the filled human evaluation CSV")
    parser.add_argument("--key-csv", required=True, help="Path to the system key CSV")
    args = parser.parse_args()

    summary = summarize_human_eval(Path(args.filled_csv), Path(args.key_csv))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
