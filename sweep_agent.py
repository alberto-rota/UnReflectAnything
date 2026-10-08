#  MODULES AND DATASET LOADING

from pathlib import Path

import yaml
from rich.traceback import install

import main
import wandb

# FIxing the issue
from utilities import *
from utilities.config import _deep_merge_config, _load_config_yaml

install(show_locals=False)


def build_experiment_config(config_file, experiment):
    """Merge ``<config_file dir>/<experiment>.yaml`` onto ``config_file``.

    Both files use the training-config layout (``parameters: {KEY: {value}}``);
    ``config_file`` may inherit through ``BASE_CONFIG``. Nested values merge as
    in ``BASE_CONFIG`` inheritance, so an arm only lists what it switches on.

    Returns:
        Flat ``{KEY: value}`` dict for ``main.run_pipeline``.
    """
    base_path = Path(config_file).expanduser().resolve()
    parameters = dict(_load_config_yaml(base_path)["parameters"])
    with (base_path.parent / f"{experiment}.yaml").open() as f:
        overlay = yaml.safe_load(f)["parameters"]
    for key, value in overlay.items():
        parameters[key] = _deep_merge_config(parameters.get(key, {}), value)
    return {k: v.get("value") for k, v in parameters.items() if v is not None}


def sweep_agent():
    with wandb.init() as run:
        config_dict = dict(run.config)
        experiment = config_dict.pop("EXPERIMENT", None)
        config_file = config_dict.pop("CONFIG_FILE", None)
        if experiment is not None:
            # Sweep v3 style: the sweep picks a named arm; any other sweep
            # parameter still overrides the merged config.
            config_dict = {
                **build_experiment_config(config_file, experiment),
                **config_dict,
            }
            config_dict["WANDB_ENTITY"] = run.entity
            config_dict["WANDB_PROJECT"] = run.project
            run.config.update(config_dict, allow_val_change=True)
            run.tags = tuple(run.tags) + (experiment,)
            run.name = f"{experiment}-{run.id}"
        main.run_pipeline(mode="train", config=config_dict)


if __name__ == "__main__":
    sweep_agent()
