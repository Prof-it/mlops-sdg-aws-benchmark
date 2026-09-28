from pathlib import Path
from typing import override
import pandas as pd
import pytest
from botocore.exceptions import BotoCoreError

from cloud_runner.cloud_runner import CloudExecutionError, CloudRunner
from cloud_runner.aws_sdg_cloud_runner import AwsSdgCloudRunner
from entity.aws_sdg_configuration_set import AwsSdgConfigurationSet
from generation_manager.generation_manager import Individual


def _config(num_inference_steps: int = 10, storage_type: int = 1, compute_units: int = 1) -> AwsSdgConfigurationSet:
    return AwsSdgConfigurationSet(
        num_inference_steps=num_inference_steps, resolution=512, scheduler=3,
        num_generated_images=100, generator_vcpus=8, generator_gpu_type=0,
        evaluator_vcpus=8, evaluator_gpu_type=0,
        compute_units=compute_units, storage_type=storage_type,
    )


def _row(config: AwsSdgConfigurationSet, accuracy=None, runtime=None, cost=None) -> dict:
    """Row matching the columns AwsSdgExperimentRunner._match_candidate_by_configuration() reads."""
    return {
        "num_inference_steps": config._num_inference_steps,
        "resolution": config._resolution,
        "scheduler": config._scheduler,
        "num_generated_images": config._num_generated_images,
        "generator_vcpus": config._generator_vcpus,
        "generator_gpu_type": config._generator_gpu_type,
        "evaluator_vcpus": config._evaluator_vcpus,
        "evaluator_gpu_type": config._evaluator_gpu_type,
        "compute_units": config._compute_units,
        "storage_type": config._storage_type,
        "accuracy": accuracy,
        "runtime": runtime,
        "cost": cost,
    }


def _candidates_csv(tmp_path: Path, rows: list[dict]) -> Path:
    """Disposable copy per test; the file is mutated in place so it must never be a shared fixture."""
    path = tmp_path / "candidates_evaluated_0.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


class StubAwsCloudRunner(AwsSdgCloudRunner):
    """Deterministic per-candidate results keyed by template, so multi-candidate order doesn't matter.
        Mocked AwsSdgCloudRunner
    """

    __test__ = False

    def __init__(self, results_by_template: dict[str, tuple[float, float, float]]):
        self._results_by_template = results_by_template

    @override
    def _run_cloud_execution(self, template_path, config):
        return self._results_by_template[template_path]


class TestUpdateCandidatesFile:
    def test_updates_only_the_matching_row(self, tmp_path):
        target, other = _config(num_inference_steps=10), _config(num_inference_steps=25)
        candidates_file = _candidates_csv(tmp_path, [_row(other), _row(target)])
        runner = AwsSdgCloudRunner()

        runner._update_candidates_file(candidates_file, Individual(config=target), accuracy=0.4, runtime=120.0, cost=0.9)

        df = pd.read_csv(candidates_file)
        updated = df[df["num_inference_steps"] == 10].iloc[0]
        untouched = df[df["num_inference_steps"] == 25].iloc[0]
        assert (updated["accuracy"], updated["runtime"], updated["cost"]) == (0.4, 120.0, 0.9)
        assert untouched[["accuracy", "runtime", "cost"]].isna().all()

    def test_preserves_unrelated_columns(self, tmp_path):
        """write_candidates_to_csv() emits extra pred_*/*_value columns that must survive the update."""
        config = _config()
        row = _row(config)
        row.update({"feasible": True, "pred_accuracy": 0.1, "pred_runtime": 10.0, "pred_cost": 0.2})
        candidates_file = _candidates_csv(tmp_path, [row])
        runner = AwsSdgCloudRunner()

        runner._update_candidates_file(candidates_file, Individual(config=config), accuracy=0.5, runtime=99.0, cost=1.2)

        df = pd.read_csv(candidates_file)
        assert df.loc[0, "feasible"] == True
        assert df.loc[0, "pred_accuracy"] == pytest.approx(0.1)

    def test_no_match_leaves_file_unchanged(self, tmp_path):
        stored, absent = _config(num_inference_steps=10), _config(num_inference_steps=50)
        candidates_file = _candidates_csv(tmp_path, [_row(stored)])
        runner = AwsSdgCloudRunner()

        runner._update_candidates_file(candidates_file, Individual(config=absent), accuracy=0.4, runtime=1.0, cost=1.0)

        assert pd.read_csv(candidates_file)["accuracy"].isna().all()


class TestMatchCandidateByConfiguration:
    def test_matches_on_all_ten_dimensions(self):
        runner = AwsSdgCloudRunner()
        config = _config(num_inference_steps=25, storage_type=2, compute_units=3)
        df = pd.DataFrame([_row(_config()), _row(config), _row(_config(num_inference_steps=25))])

        mask = runner._match_candidate_by_configuration(config, df)

        assert mask.tolist() == [False, True, False]


class TestRunExperiments:
    def test_updates_the_csv_for_each_candidate(self, tmp_path):
        cfg_a, cfg_b = _config(num_inference_steps=10), _config(num_inference_steps=25)
        candidates_file = _candidates_csv(tmp_path, [_row(cfg_a), _row(cfg_b)])
        ind_a, ind_b = Individual(config=cfg_a), Individual(config=cfg_b)
        ind_a.template, ind_b.template = ind_a.config.encode(), ind_b.config.encode()

        runner = StubAwsCloudRunner(results_by_template={
            ind_a.config.encode(): (0.3, 100.0, 1.0),
            ind_b.config.encode(): (0.4, 200.0, 2.0),
        })

        runner.run_experiments([ind_a, ind_b], candidates_file)

        df = pd.read_csv(candidates_file).set_index("num_inference_steps")
        assert tuple(df.loc[10, ["accuracy", "runtime", "cost"]]) == (0.3, 100.0, 1.0)
        assert tuple(df.loc[25, ["accuracy", "runtime", "cost"]]) == (0.4, 200.0, 2.0)


def test_aws_botocore_errors_are_wrapped_as_cloud_execution_errors(monkeypatch):
    def fail_client_creation(service_name):
        raise BotoCoreError()

    monkeypatch.setattr("cloud_runner.aws_sdg_cloud_runner.boto3.client", fail_client_creation)

    with pytest.raises(CloudExecutionError) as error:
        AwsSdgCloudRunner()._run_cloud_execution(Path("template.json"), _config())

    assert isinstance(error.value.__cause__, BotoCoreError)
