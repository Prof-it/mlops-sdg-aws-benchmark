"""Count executions per generator/evaluator image version for a results folder.

Each execution is identified by its CloudFormation template
(pipeline_template_*.json); image versions are read from the template
parameter defaults (GeneratorImageVersion / EvaluatorImageVersion).

Usage:
    python summarize_image_version.py R2 B2 B1
    python summarize_image_version.py --results-dir results R2
"""
import argparse
import json
from collections import Counter
from pathlib import Path

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def read_versions(template: Path):
    params = json.loads(template.read_text(encoding="utf-8")).get("Parameters", {})
    return (
        params.get("GeneratorImageVersion", {}).get("Default", "unknown"),
        params.get("EvaluatorImageVersion", {}).get("Default", "unknown"),
    )


def summarize(param_dir: Path):
    gen, ev, pairs = Counter(), Counter(), Counter()
    for template in sorted(param_dir.rglob("pipeline_template_*.json")):
        if "regression-test" in template.name:
            continue
        g, e = read_versions(template)
        gen[g] += 1
        ev[e] += 1
        pairs[(g, e)] += 1
    return gen, ev, pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("params", nargs="+", help="input parameter folders under results/ (e.g. R2 B1 B2)")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = ap.parse_args()

    for name in args.params:
        gen, ev, pairs = summarize(args.results_dir / name)
        print(f"== {name} ({sum(gen.values())} executions) ==")
        print("Generator versions:")
        for v, n in sorted(gen.items()):
            print(f"  {v}: {n}")
        print("Evaluator versions:")
        for v, n in sorted(ev.items()):
            print(f"  {v}: {n}")
        print("Generator/evaluator pairs:")
        for (g, e), n in sorted(pairs.items()):
            print(f"  {g} / {e}: {n}")
        print()


if __name__ == "__main__":
    main()
