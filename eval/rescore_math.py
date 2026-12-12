"""Recompute pass@N from JSONL produced by run_math_eval.py without model calls."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryFile

from math_answer import score_predictions


def rescore(source: Path, target: Path) -> dict:
    total = passed = 0
    n_samples = None
    # Stage rows on disk so invalid inputs cannot leave a partial output.
    with TemporaryFile(mode="w+", encoding="utf-8") as staged:
        with source.open(encoding="utf-8") as src:
            for line_number, line in enumerate(src, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict) or row.get("reference") is None:
                    raise ValueError(f"line {line_number}: expected an evaluation record with a reference")
                samples = row.get("predictions")
                if not isinstance(samples, list) or not samples or not all(isinstance(s, str) for s in samples):
                    raise ValueError(f"line {line_number}: expected a nonempty array of prediction strings")
                if n_samples is None:
                    n_samples = len(samples)
                if n_samples != len(samples):
                    raise ValueError(f"line {line_number}: inconsistent sample count for pass@N")
                row.update(score_predictions(samples, row["reference"]))
                passed += int(row["pass_at_n"])
                total += 1
                staged.write(json.dumps(row, ensure_ascii=False) + "\n")
        if not total:
            raise ValueError("No evaluation records found")
        staged.seek(0)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as out:
            out.writelines(staged)
    return {"total": total, "n_samples": n_samples, "pass_at_n": passed / total, "output": str(target)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="New JSONL path. Existing files are never replaced.")
    args = parser.parse_args()
    try:
        print(json.dumps(rescore(args.source, args.out), indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
