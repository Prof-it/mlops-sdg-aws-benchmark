from typing import override
import pandas as pd
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from entity.aws_co_sdg_configuration_set import AwsSdgConfigurationSet
from sae.cloud_runner.cloud_runner import CloudRunner


class AwsSdgCloudRunner(CloudRunner[AwsSdgConfigurationSet]):

    @override
    def _run_cloud_execution(self, template_path: Path) -> tuple[float, float, float]:
        # TODO: se c'è un polling di step functions che aspetta la fine poi va a leggere il bucket
        # TODO: legge il file nel bucket e restituisce il risultato
        # TODO: # deve capire quando la pipeline è terminata e leggere dal bucket il risultato e aggiornare il file dei candidati
        return 13.0, 15.0, 12.0

    @override
    def _match_candidate_by_configuration(self, config: AwsSdgConfigurationSet, df: pd.DataFrame):
        return (
            (df['num_inference_steps'] == config._num_inference_steps) &
            (df['resolution'] == config._resolution) &
            (df['scheduler'] == config._scheduler) &
            (df['num_generated_images'] == config._num_generated_images) &
            (df['generator_vcpus'] == config._generator_vcpus) &
            (df['generator_gpu_type'] == config._generator_gpu_type) &
            (df['evaluator_vcpus'] == config._evaluator_vcpus) &
            (df['evaluator_gpu_type'] == config._evaluator_gpu_type) &
            (df['compute_units'] == config._compute_units) &
            (df['storage_type'] == config._storage_type)
        )
