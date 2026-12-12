"""Count executions per generator/evaluator image version and sum their cost for a results folder.

Executions are read from the execution files of the folder:
    lhs_samples*.csv    initial samples (rows with an accuracy value)
    first_run_pb.csv    practitioner baseline main runs (rows with an accuracy value)
    candidates/*.csv    evaluated candidates (rows with an accuracy value)
    validations.csv     repeated validation runs (runtime_k, k >= 2)

For practitioner_baseline_aws the files are read from its efs-based/ subfolder.

Folders without execution files (E1, E2, E3) are read from their metric files
instead: every runtime-cost-metrics*.json with an eval_metrics*.json of the same
suffix (e.g. " (2)") in its directory is one execution, matched with the
template pipeline_template_<config_encoded>.json in that directory.

Each execution is encoded as its CloudFormation template name
(pipeline_template_<encoding>.json, see AwsSdgConfigurationSet.encode) and
matched with that template in the folder; image versions are read from the
template parameter defaults (GeneratorImageVersion / EvaluatorImageVersion).
When a template name occurs in several folders, repeat k is matched under
repeated_observations/k/ (or repeat-k/), candidates under
candidates_observations/, initial samples under the other folders. 
Templates not referenced by any execution are ignored.

The cost of an execution is costs.total_actual_usd of its runtime-cost-metrics
file: for executions from execution files, runtime-cost-metrics.json in the
directory of the matched template (or another runtime-cost-metrics*.json there
with the same config_encoded). Costs are summed per source (initial samples,
candidates, validations, ...) and over the folder.

Usage:
    python summarize_image_version.py R2 B2 B1 practitioner_baseline_aws E1 E2 E3
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[3] / "results"
REPEATED_DIR = "repeated_observations"
VALIDATIONS_FILE = "validations.csv"
PB_SUBDIR = "efs-based"
RUNTIME_METRICS = "runtime-cost-metrics"
EVAL_METRICS = "eval_metrics"


def read_versions(template: Path):
    params = json.loads(template.read_text(encoding="utf-8")).get("Parameters", {})
    return (
        params.get("GeneratorImageVersion", {}).get("Default", "unknown"),
        params.get("EvaluatorImageVersion", {}).get("Default", "unknown"),
    )


def encode(row, scheduler_col: str, storage_col: str, feasible: bool) -> str:
    return (
        f"pipeline_template_steps{int(row['num_inference_steps'])}"
        f"_res{int(row['resolution'])}_sched{int(row[scheduler_col])}"
        f"_nimgs{int(row['num_generated_images'])}"
        f"_gvcpus{int(row['generator_vcpus'])}_ggpu{int(row['generator_gpu_type'])}"
        f"_evcpus{int(row['evaluator_vcpus'])}_egpu{int(row['evaluator_gpu_type'])}"
        f"_compute{int(row['compute_units'])}_stype{int(row[storage_col])}"
        f"_feasible{int(feasible)}"
    )


def is_feasible(value) -> bool:
    return str(value).strip().upper() in ("TRUE", "1", "1.0")


def load_executions(param_dir: Path) -> list[tuple[str, str, int]]:
    """(source, template name, repeat) of every execution; repeat 1 = first run."""
    executions = []
    sources = [(f.name, f) for f in sorted(param_dir.glob("lhs_samples*.csv"))]
    sources += [(f.name, f) for f in sorted(param_dir.glob("first_run_pb*.csv"))]
    sources += [(f"candidates/{f.name}", f) for f in sorted((param_dir / "candidates").glob("*.csv"))]
    for source, f in sources:
        df = pd.read_csv(f).dropna(subset=["accuracy"])
        for _, row in df.iterrows():
            name = encode(row, "scheduler", "storage_type", is_feasible(row["feasible"]))
            executions.append((source, name, 1))

    validations = param_dir / VALIDATIONS_FILE
    if validations.exists() and validations.stat().st_size > 0:
        df = pd.read_csv(validations)
        repeats = sorted(
            int(c.split("_")[1]) for c in df.columns if c.startswith("runtime_") and int(c.split("_")[1]) >= 2
        )
        for _, row in df.iterrows():
            name = encode(row, "scheduler_ix", "storage_ix", True)
            for k in repeats:
                if pd.notna(row[f"runtime_{k}"]):
                    executions.append((VALIDATIONS_FILE, name, k))
    return executions


def index_templates(param_dir: Path) -> dict[str, list[Path]]:
    index = defaultdict(list)
    for template in sorted(param_dir.rglob("pipeline_template_*.json")):
        if "regression-test" not in template.name:
            index[template.stem].append(template)
    return index


def find_template(templates: list[Path], param_dir: Path, source: str, repeat: int):
    """Template of one execution, preferring the folder that matches its source:
    repeated_observations/<repeat>/ or repeat-<repeat>/ for repeats,
    candidates_observations/ for candidates, any other folder for initial samples."""
    def score(path: Path):
        parts = path.relative_to(param_dir).parts
        top = parts[0]
        if top == REPEATED_DIR:
            path_repeat = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
            return 2 if path_repeat == repeat else 0
        match = re.fullmatch(r"repeat-(\d+)", top)
        if match:
            return 2 if int(match.group(1)) == repeat else 0
        if repeat != 1:
            return 0
        from_candidates = source.startswith("candidates/")
        return 2 if (top == "candidates_observations") == from_candidates else 1

    return max(templates, key=score, default=None)


def read_metrics(metrics: Path) -> dict:
    return json.loads(metrics.read_text(encoding="utf-8"))


def read_cost(metrics: Path):
    return read_metrics(metrics).get("costs", {}).get("total_actual_usd")


def find_metrics(template: Path):
    """runtime-cost-metrics file in the template's directory for that template."""
    default = template.parent / f"{RUNTIME_METRICS}.json"
    if default.exists():
        return default
    encoded = template.stem.removeprefix("pipeline_template_")
    for metrics in sorted(template.parent.glob(f"{RUNTIME_METRICS}*.json")):
        if read_metrics(metrics).get("config_encoded") == encoded:
            return metrics
    return None


def execution_sources(param_dir: Path) -> list[Path]:
    sources = list(param_dir.glob("lhs_samples*.csv")) + list(param_dir.glob("first_run_pb*.csv"))
    sources += list((param_dir / "candidates").glob("*.csv"))
    validations = param_dir / VALIDATIONS_FILE
    if validations.exists() and validations.stat().st_size > 0:
        sources.append(validations)
    return sources


def metric_executions(param_dir: Path):
    """(source, template name, template or None, metrics) of every runtime-cost-metrics
    file; the template is None when no eval_metrics file has the same suffix."""
    for metrics in sorted(param_dir.rglob(f"{RUNTIME_METRICS}*.json")):
        suffix = metrics.name[len(RUNTIME_METRICS):]
        source = metrics.relative_to(param_dir).as_posix()
        encoded = read_metrics(metrics).get("config_encoded", "unknown")
        name = f"pipeline_template_{encoded}"
        template = metrics.parent / f"{name}.json"
        if not (metrics.parent / f"{EVAL_METRICS}{suffix}").exists():
            name += f" (no {EVAL_METRICS}{suffix})"
            template = None
        yield source, name, template if template is not None and template.exists() else None, metrics


def resolve_executions(param_dir: Path):
    """(source label, description, template or None, metrics or None) of every execution."""
    if execution_sources(param_dir):
        index = index_templates(param_dir)
        for source, name, repeat in load_executions(param_dir):
            template = find_template(index.get(name, []), param_dir, source, repeat)
            metrics = find_metrics(template) if template is not None else None
            yield source.split("/")[0], f"{source} [repeat {repeat}]: {name}", template, metrics
    else:
        for source, name, template, metrics in metric_executions(param_dir):
            yield RUNTIME_METRICS, f"{source}: {name}", template, metrics


def summarize(param_dir: Path):
    gen, ev, sources, costs, missing = Counter(), Counter(), Counter(), Counter(), []
    for source, description, template, metrics in resolve_executions(param_dir):
        if template is None:
            missing.append(description)
            continue
        g, e = read_versions(template)
        gen[g] += 1
        ev[e] += 1
        sources[source] += 1
        cost = read_cost(metrics) if metrics is not None else None
        if cost is not None:
            costs[source] += cost
    return gen, ev, sources, costs, missing


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("params", nargs="+", help="input parameter folders under results/ (e.g. R2 B1 B2 E3)")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = ap.parse_args()

    for name in args.params:
        param_dir = args.results_dir / name
        if (param_dir / PB_SUBDIR / "first_run_pb.csv").exists():
            param_dir = param_dir / PB_SUBDIR
        gen, ev, sources, costs, missing = summarize(param_dir)
        print(f"== {name} ({sum(gen.values())} executions) ==")
        print("Executions per source:")
        for s, n in sorted(sources.items()):
            print(f"  {s}: {n}")
        print("Cost per source (USD):")
        for s, c in sorted(costs.items()):
            print(f"  {s}: {c:.2f}")
        print(f"  total: {sum(costs.values()):.2f}")
        print("Generator versions:")
        for v, n in sorted(gen.items()):
            print(f"  {v}: {n}")
        print("Evaluator versions:")
        for v, n in sorted(ev.items()):
            print(f"  {v}: {n}")
        if missing:
            print(f"Executions without a template ({len(missing)}):")
            for description in missing:
                print(f"  {description}")
        print()


if __name__ == "__main__":
    main()
