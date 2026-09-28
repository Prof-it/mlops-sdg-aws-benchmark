from pathlib import Path
import pandas as pd
from abc import abstractmethod

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from entity.configuration_set import ConfigurationSet
from sae.generation_manager.generation_manager import Individual


class CloudExecutionError(RuntimeError):
    """An expected failure while executing an experiment on a cloud provider."""


class CloudRunner[D: ConfigurationSet]:

    def run_experiments(self, candidates: list[Individual], candidates_file: Path):
        for candidate in candidates:
            print(f"Retrieved template path: {candidate.template}")
            print(f"Preparing execution on cloud...")
            accuracy, runtime, cost = self._run_cloud_execution(candidate.template, candidate.config)
            print(f"Experiment results - Accuracy: {accuracy}, Runtime: {runtime}, Cost: {cost}")
            self._update_candidates_file(candidates_file, candidate, accuracy, runtime, cost)

    def _update_candidates_file(self, candidates_file: Path, candidate: Individual, accuracy: float, runtime: float, cost: float):
        """
            Update the candidates file with the results of the experiment for the given candidate.
        """
        df = pd.read_csv(candidates_file)
        # df.loc mask is returned by _match_candidate_by_configuration and then here update accuracy, runtime cost columns
        mask = self._match_candidate_by_configuration(candidate.config, df)
        df.loc[mask, ['accuracy', 'runtime', 'cost']] = [accuracy, runtime, cost]
        df.to_csv(candidates_file, index=False)

    @abstractmethod
    def _run_cloud_execution(self, template_path: Path, config: D) -> tuple[float, float, float]:
        raise NotImplementedError("Subclasses must implement _run_cloud_execution()")

    @abstractmethod
    def _match_candidate_by_configuration(self, config: D, df: pd.DataFrame):
        raise NotImplementedError("Subclasses must implement _match_candidate_by_configuration()")
