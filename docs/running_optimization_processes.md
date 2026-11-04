# Running the Optimization Processes

This guide explains how to run the SAE-based optimization framework exposed by [src/sae/main.py](src/sae/main.py), including the main joint (model + cloud) optimization and the two decoupled baselines (model-only and cloud-only), together with their LHS sampling and resume commands.

## 1. Overview

`main.py` is a CLI entry point built with `argparse` and exposes two axes of choice:

1. **`algorithm`** — which optimization variant to run:
   - `main` — the joint SAE algorithm (`SaeAlgorithm`), optimizing model and cloud/infrastructure parameters together.
   - `model-only` — the decoupled model-only baseline (`ModelOnlySaeAlgorithm`).
   - `cloud-only` — the decoupled cloud-only baseline (`CloudOnlySaeAlgorithm`).
   - `lhs-sampler`, `model-only-lhs-sampler`, `cloud-only-lhs-sampler` — generate the initial Latin Hypercube Sampling (LHS) population for the corresponding algorithm above.
2. **`mode`** — for `main`, `model-only` and `cloud-only`, whether to `start` a fresh run or `resume` an interrupted one from a checkpoint.

The general invocation shape is:

```bash
python3 src/sae/main.py <algorithm> <mode> [options...]
```

### Environment variables

The root `.env` file is local and git-ignored. For example:

```dotenv
PYTHONPATH=C:\path\to\mlops-sdg-aws-benchmark\src
```

In VS Code, add these settings to `.vscode/settings.json`:

```jsonc
{
    "python.envFile": "${workspaceFolder}/.env",
    "python.terminal.useEnvFile": true
}
```

For terminals outside VS Code, set the same variable before running the command:

```powershell
# Windows PowerShell
$env:PYTHONPATH = "$PWD\src"
python src\sae\main.py <algorithm> <mode> [options...]

# Windows Command Prompt
set PYTHONPATH=%CD%\src
python src\sae\main.py <algorithm> <mode> [options...]

# Ubuntu
export PYTHONPATH="$PWD/src"
python3 src/sae/main.py <algorithm> <mode> [options...]
```

The variable applies only to the current terminal session. Use `;` on Windows and `:` on
Ubuntu when appending to an existing `PYTHONPATH`.

## 2. Step 1 — Generate the initial LHS sample

Before starting any optimization run, an initial population must be sampled via Latin Hypercube Sampling. Each algorithm variant has its own sampler command, all sharing the same options:

| Option | Description | Default |
|---|---|---|
| `--provider` | Cloud provider, `AWS` or `AZURE` (required) | — |
| `--n-samples` | Number of feasible samples to keep | 45 |
| `--oversample` | Number of raw candidates generated before filtering to feasible ones | 103 |
| `--seed` | Random seed, for reproducibility | 46 |
| `--output-dir` | Folder where `lhs_samples.csv` is written (created if missing) | `data/` |

### Joint (main) algorithm

```bash
python3 src/sae/main.py lhs-sampler --provider AWS --n-samples 76 --seed 550284 --output-dir logs/lhs/R2
```

### Model-only baseline

```bash
python3 src/sae/main.py model-only-lhs-sampler --provider AWS --n-samples 20 --seed 49858 --output-dir logs/lhs/B1
```

### Cloud-only baseline

```bash
python3 src/sae/main.py cloud-only-lhs-sampler --provider AWS --n-samples 50 --seed 50204 --output-dir logs/lhs/B2
```

Each of these commands writes an `lhs_samples.csv` file of sampled configurations to `--output-dir` (default `data/`). That file is later passed as `--lhs-file` to the corresponding `start` command; the measured files of the paper runs are `results/R2/lhs_samples.csv`, `results/B1/lhs_samples_mo.csv` and `results/B2/lhs_samples_bo.csv`. An existing `lhs_samples.csv` in `--output-dir` is overwritten, so use a separate folder per run and do not point it at a `results/` folder that holds measured samples.

The initial LHS configurations must have real `accuracy`, `runtime`, and `cost` values in that CSV before `start`.

### 2.1. Choose the cloud measurement mode

Set `AUTOMATIC_MEASUREMENT` in [src/sae/parameters.py](../src/sae/parameters.py) before `start` or `resume`. It is a Python parameter, not a CLI option, and controls candidate measurement for all three AWS optimization variants when `OFFLINE_EXECUTION = False`; it does not measure the initial LHS sample.

- `True`: ask for confirmation before each batch, execute the candidates on AWS, update their CSV with real objectives, and resume the optimizer automatically after the entire batch succeeds. Declining the prompt pauses for manual measurement.
- `False`: return after writing the batch artifacts, allowing users to measure manually and invoke CLI `resume`.

**To preserve reproducibility of the experiments reported in the paper, set `AUTOMATIC_MEASUREMENT = False`.** Follow the [recorded measurement and duplicate-handling requirements](aws_sdg_outputs.md#24-reproducibility-issues).

The checkpoint, candidate CSV, and CloudFormation template files are written **before measurement starts**, regardless of the selected measurement mode. This preserves manual measurement as an alternative (`False`) or a fallback if automatic execution is declined or fails. Default paths are `logs/checkpoints/checkpoint_fe<FE>_gen<GEN>.pkl`, `logs/candidates/candidates_evaluated_<GEN>.csv`, and `logs/configurations/aws/pipeline_template_<config_encoded>/pipeline_template_<config_encoded>.json`.

If automatic execution raises `CloudExecutionError`, the optimizer pauses and retains measurements already written for completed candidates. Inspect the failed AWS execution and any remaining resources, complete the pending measurements using the saved templates, then invoke `resume` with the checkpoint and fully measured CSV. Unmeasured rows initially contain surrogate predictions in both the `pred_*` and objective columns: replace `accuracy`, `runtime`, and `cost` with real values for every candidate before resuming. Set `AUTOMATIC_MEASUREMENT = False` if subsequent batches should also use manual measurement.

## 3. Step 2 — Start an optimization run

All three algorithms (`main`, `model-only`, `cloud-only`) share the same `start` options:

| Option | Description | Default |
|---|---|---|
| `--lhs-file` | Path to the CSV produced by the LHS sampler (required) | — |
| `--fe` | Number of function evaluations (fitness evaluations) budget (required) | — |
| `--provider` | Cloud provider, `AWS` or `AZURE` (required) | — |
| `--crossover-seed` | Seed for the crossover operator | 42 |
| `--mutation-seed` | Seed for the mutation operator | 99 |
| `--ranking-seed` | Seed for the ranking/selection step | 7 |
| `--parent-sampler-seed` | Seed for parent sampling | 123 |
| `--random-forest-state-seed` | Seed for the surrogate Random Forest model | 42 |
| `--p0` | Initial probability parameter | 0.45 |
| `--bar-A` | Accuracy constraint threshold | 0.37 |
| `--bar-C` | Budget constraint (cost) | 1.5 |
| `--bar-T` | Time limit constraint, in seconds | 3600.0 |

### Joint (main) algorithm

```bash
python3 src/sae/main.py main start --lhs-file results/R2/lhs_samples.csv --fe 95 --provider AWS \
    --crossover-seed 60417 \
    --mutation-seed 11558 \
    --ranking-seed 64717 \
    --parent-sampler-seed 9106 \
    --random-forest-state-seed 34915 \
    --p0 0.55 \
    --bar-A 0.319 \
    --bar-C 1.5 \
    --bar-T 2276
    --duplicates-reproducibility true
```

`--duplicates-reproducibility` true allows duplicate candidates to remain in the early optimization generations so the run reported in the paper can be reproduced faithfully. This requires additional manual intervention described in [Reproducibility issues](aws_sdg_outputs.md#24-reproducibility-issues).
> Note: --duplicates-reproducibility true is not needed for offline SAEA executions.

### Model-only baseline

```bash
python3 src/sae/main.py model-only start --lhs-file results/B1/lhs_samples_mo.csv --fe 95 --provider AWS \
    --crossover-seed 40054 \
    --mutation-seed 51794 \
    --ranking-seed 35839 \
    --parent-sampler-seed 16352 \
    --random-forest-state-seed 57967 \
    --p0 0.55 \
    --bar-A 0.319 \
    --bar-C 1.5 \
    --bar-T 2276
```

### Cloud-only baseline

```bash
python3 src/sae/main.py cloud-only start --lhs-file results/B2/lhs_samples_bo.csv --fe 95 --provider AWS \
    --crossover-seed 22196 \
    --mutation-seed 43762 \
    --ranking-seed 40867 \
    --parent-sampler-seed 45215 \
    --random-forest-state-seed 49883 \
    --p0 0.55 \
    --bar-A 0.319 \
    --bar-C 1.5 \
    --bar-T 2276
```

> **Note:** Since seeds are randomized per run, keep track of the seed values you use so that a run can be reproduced or repeated later.

## 4. Step 3 — Resume an interrupted run

Long-running optimizations require real (cloud) measurements for selected candidate batches, so a run can be interrupted and later resumed from a checkpoint. Use the CLI `resume` after manual measurement or automatic-measurement fallback; a successful automatic batch invokes the same resume logic directly. The `resume` mode is available for `main`, `model-only` and `cloud-only`, and shares the same options:

| Option | Description |
|---|---|
| `--checkpoint` | Path to the `.pkl` checkpoint file saved by the previous run (required) |
| `--candidates` | Path to the CSV file with the real-world evaluation results for the pending candidates (required) |
| `--provider` | Cloud provider, `AWS` or `AZURE` (required) |

Checkpoints are stored as `checkpoint_fe<FE>_gen<GEN>.pkl` under the `CHECKPOINT_DIR` directory, and the candidates to evaluate as `candidates_evaluated_<GEN>.csv` under the `CANDIDATES_DATA_DIR` directory (either may be moved to a `results/<run>/` subfolder). These directories, along with the plots and Pareto front output directories (`PLOT_DIR`, `LOGS_DIR` and `PARETO_FRONT_DIR`), are configured in [src/sae/parameters.py](../src/sae/parameters.py) and can be changed there if a different location is needed. The default `/logs` folder is not committed in the code.

### Joint (main) algorithm

```bash
python3 src/sae/main.py main resume --provider AWS \
    --checkpoint results/R2_95/checkpoints/checkpoint_fe94_gen56.pkl \
    --candidates results/R2_95/candidates/candidates_evaluated_56.csv
```

### Model-only baseline

```bash
python3 src/sae/main.py model-only resume --provider AWS \
    --checkpoint results/B1/checkpoints/checkpoint_fe22_gen2.pkl \
    --candidates results/B1/candidates/candidates_evaluated_2.csv
```

### Cloud-only baseline

```bash
python3 src/sae/main.py cloud-only resume --provider AWS \
    --checkpoint results/B2/checkpoints/checkpoint_fe32_gen5.pkl \
    --candidates results/B2/candidates/candidates_evaluated_5.csv
```

In manual mode, resume/measure cycles are repeated (updating `--checkpoint` and `--candidates` to the latest generation files) until the function evaluation budget (`--fe`) set at `start` time is reached. In automatic mode, successful batches continue this cycle directly, with a confirmation prompt before each new measurement batch.

## 5. Repeated validations on the final Pareto set

Once a final Pareto front has been collected, its configurations can be re-validated multiple times to check the stability of the results, independently of the SAE optimization loop. This is done by regenerating the IaC templates directly via [src/aws/config_to_iac.py](../src/aws/config_to_iac.py).

The `__main__` block of `config_to_iac.py` builds a single sample `AwsSdgConfigurationSet` and calls `config_to_cloudformation(config, generator_seed, evaluator_seed, classes)` on it. To replicate a validation experiment for a given Pareto-front candidate:

1. Replace the hardcoded `sample = AwsSdgConfigurationSet(...)` in the `__main__` block of `config_to_iac.py` using the configuration values.
2. Vary the `generator_seed` argument passed to `config_to_cloudformation(...)` between repetitions, so each validation run generates a synthetic dataset with a different random seed while keeping the rest of the configuration fixed.
3. Vary the `classes` argument (e.g. alternating between subsets of `["airplane", "elephant", "bus", "horse", "stop_sign"]`), rather than overfitting to the classes used during optimization (`CLASSES` in [src/sae/parameters.py](../src/sae/parameters.py)).
4. Re-run `python3 src/aws/config_to_iac.py` for each `(generator_seed, classes)` combination; every invocation writes a new `pipeline_template_<config_encoded>.json` file under `configurations/aws/`.
5. Deploy/run each generated template on the cloud provider as usual and collect its evaluation metrics for comparison against the original optimization result.

> **Note:** `evaluator_seed` can be varied the same way if the validation in the evaluation stage also needs to be re-randomized between repetitions.

## 6. Typical end-to-end workflow

```mermaid
flowchart TD
    A["lhs-sampler / model-only-lhs-sampler / cloud-only-lhs-sampler"] --> B["main / model-only / cloud-only start"]
    B --> I["Save checkpoint, candidate CSV and templates before measurement"]
    I --> C["Measure candidates: automatic AWS runner or manual workflow"]
    C --> D["Resume: automatic after success, or CLI after manual measurement"]
    D --> E{"FE budget reached?"}
    E -- No --> I
    E -- Yes --> F["Final Pareto front CSV"]
    F --> G["Repeated validations: config_to_iac.py with varied generator_seed / classes"]
    G --> H["Compare validation metrics against optimization result"]
```

1. Run the appropriate `*-lhs-sampler` command to produce the initial population CSV.
2. Populate the LHS CSV with real measurements, then run `start`. For each selected batch, the optimizer saves a checkpoint, candidate CSV, and templates before measurement.
3. Measure the candidates using the chosen mode: confirm automatic AWS execution, or deploy the saved templates manually and update the candidate CSV (`AUTOMATIC_MEASUREMENT` parameter).
4. After manual measurement, run `resume` pointing to the latest checkpoint and fully measured candidate CSV. Successful automatic batches perform this step directly.
5. Repeat steps 3–4 until the `--fe` budget is exhausted, then collect the final Pareto front.
6. Re-validate selected Pareto-front configurations by regenerating their templates with `config_to_iac.py`, varying `generator_seed` and `classes` across repetitions, and comparing the resulting metrics against the original optimization run.

Alternatively, to perform a full repeated run rather than validating only the final Pareto set, repeat the complete workflow in Sections 1–4. Use different seed values and a different classes selection (`CLASSES` constant in [src/sae/parameters.py](../src/sae/parameters.py)) for each repetition, then compare the resulting Pareto fronts and evaluation metrics across runs.
