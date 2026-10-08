"""Write one smoke-test training config per sweep arm (merged base + arm).

    python scripts/write_sweep_smoke_configs.py config/sweep_v3.yaml tmp/sweep_v3_smoke

Each output is a plain training config (no BASE_CONFIG) for
scripts/launch_capped.sh: the arm exactly as the sweep would build it, with a
48-image epoch, 3 val + 2 test batches and no W&B/MLCP.
"""

import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sweep_agent import build_experiment_config  # noqa: E402

SMOKE = {
    "FEW_IMAGES_ALL_DATASETS": True,
    "EPOCHS": 1,
    "MAX_VALIDATION_BATCHES": 3,
    "MAX_TEST_BATCHES": 2,
    "LOG_INTERVAL": 1,
    "IMAGE_LOG_INTERVAL": 6,
    "MEMORY_MONITORING": True,
    "NO_WANDB": True,
    "MLCP_ENABLED": False,
}


def main(sweep_yaml, out_dir):
    sweep = yaml.safe_load(Path(sweep_yaml).read_text())
    config_file = sweep["parameters"]["CONFIG_FILE"]["value"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for arm in sweep["parameters"]["EXPERIMENT"]["values"]:
        config = build_experiment_config(config_file, arm)
        config.update(SMOKE)
        config["DATASET_SAMPLING"] = {**config["DATASET_SAMPLING"], "SAMPLES_PER_EPOCH": 48}
        config["NOTES"] = f"smoke: sweep v3 arm {arm}"
        path = out / f"{arm}.yaml"
        path.write_text(
            yaml.safe_dump({"parameters": {k: {"value": v} for k, v in config.items()}})
        )
        print(path)


if __name__ == "__main__":
    main(*sys.argv[1:3])
