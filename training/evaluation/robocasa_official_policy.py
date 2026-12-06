"""Load the fixed, official RoboCasa policy with its checkpoint assets."""

import dataclasses
from pathlib import Path

from openpi.models.pi0_config import Pi0Config
from openpi.policies import policy_config
from openpi.shared import normalize
from openpi.training import config


OFFICIAL_POLICY_CONFIG = "pi05_pretrain_human300"
OFFICIAL_POLICY_MODEL = Pi0Config(pi05=True, max_token_len=200)


@dataclasses.dataclass(frozen=True)
class OfficialRoboCasaDataConfig(config.LeRobotRobocasaDataConfig):
    """Use the official checkpoint's z-score normalization with RoboCasa inputs."""

    def create_base_config(self, assets_dirs, model_config):
        base = super().create_base_config(assets_dirs, model_config)
        return dataclasses.replace(base, use_quantile_norm=False)


def create_official_policy(checkpoint_dir: Path, seed: int):
    configuration = config.TrainConfig(
        name=OFFICIAL_POLICY_CONFIG,
        model=OFFICIAL_POLICY_MODEL,
        data=OfficialRoboCasaDataConfig(),
    )
    stats = normalize.load(checkpoint_dir / "assets")
    return policy_config.create_trained_policy(configuration, checkpoint_dir, norm_stats=stats, seed=seed)
