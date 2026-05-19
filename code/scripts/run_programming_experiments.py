from __future__ import annotations

import json

from ta_assistant.programming_experiment_suite import run_programming_experiment_suite


def main() -> int:
    summary = run_programming_experiment_suite()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
