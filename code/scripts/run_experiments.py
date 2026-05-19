from __future__ import annotations

import argparse
import json

from ta_assistant.rag_experiments import run_rag_benchmark


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the local RAG benchmark and persist experiment results.")
    parser.add_argument(
        "--skip-answer-eval",
        action="store_true",
        help="Only run retrieval and routing metrics, skip LLM answer generation.",
    )
    args = parser.parse_args()

    summary = run_rag_benchmark(run_answer_eval=not args.skip_answer_eval)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
