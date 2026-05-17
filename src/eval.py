import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import hydra
import rootutils
import torch
import torch.optim as optim
from lightning import LightningDataModule, LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
# ------------------------------------------------------------------------------------ #
# the setup_root above is equivalent to:
# - adding project root dir to PYTHONPATH
#       (so you don't need to force user to install project as a package)
#       (necessary before importing any local modules e.g. `from src import utils`)
# - setting up PROJECT_ROOT environment variable
#       (which is used as a base for paths in "configs/paths/default.yaml")
#       (this way all filepaths are the same no matter where you run the code)
# - loading environment variables from ".env" in root dir
#
# you can remove it if you:
# 1. either install project as a package or move entry files to project root dir
# 2. set `root_dir` to "." in "configs/paths/default.yaml"
#
# more info: https://github.com/ashleve/rootutils
# ------------------------------------------------------------------------------------ #

from src.data.classification.h5 import SeedLMDBModule  # noqa: E402
from src.models import (  # noqa: E402
    SeedConvNeXtMultiTask,
    SeedMobileNetMultiTask,
    SeedMobileViTMultiTask,
    SeedResNetMultiTask,
    SeedSwinMultiTask,
    SeedViTMultiTask,
)
from src.utils import (  # noqa: E402
    RankedLogger,
    extras,
    instantiate_loggers,
    log_hyperparameters,
    task_wrapper,
)

log = RankedLogger(__name__, rank_zero_only=True)

MODEL_CLASS_MAP = {
    "convnext": SeedConvNeXtMultiTask,
    "mobilenet": SeedMobileNetMultiTask,
    "mobilevit": SeedMobileViTMultiTask,
    "resnet": SeedResNetMultiTask,
    "swin": SeedSwinMultiTask,
    "vit": SeedViTMultiTask,
}

FIXED_PARAMS = {
    "in_channels": 19,
    "num_classes_family": 54,
    "num_classes_genus": 339,
    "num_classes_species": 656,
    "img_size": (224, 224),
    "pretrained": False,
    "compile": False,
    "loss_weights": (0.2, 0.3, 0.5),
}

DATA_KWARGS = {
    "data_dir": "data/datasets/seeds_h5_f16",
    "path_train": "cls_train_656_h5_mt.json",
    "path_val": "cls_val_656_h5_mt.json",
    "path_test": "cls_test_656_h5_mt.json",
    "base_dirs": ["lmdb"],
    "base_dirs_sampling": ("uniform", "all", "all"),
    "batch_size": 128,
    "max_size": (224, 224),
    "num_workers": 8,
    "multi_task": True,
    "norm_mean": [
        4.22958741, 4.65815278, 5.39422979, 6.32516448,
        6.76696806, 7.16166385, 7.86540765, 7.93326052,
        9.1059645, 9.91032727, 11.16287708, 11.72479128,
        12.1569121, 13.74582418, 19.23847634, 24.38652364,
        26.03572559, 29.73527137, 30.73630755,
    ],
    "norm_std": [
        5.05861311, 5.6579692, 6.59514216, 7.83037924,
        8.43545855, 8.96547502, 9.85585419, 9.90090315,
        11.31133201, 12.21624763, 13.53856341, 14.13078388,
        14.65313848, 16.18036545, 21.36172373, 25.82700616,
        27.215448, 30.36092477, 31.21115332,
    ],
    "persistent_workers": True,
    "prefetch_factor": 8,
    "pin_memory": True,
}


@task_wrapper
def evaluate(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Evaluates given checkpoint on a datamodule testset.

    This method is wrapped in optional @task_wrapper decorator, that controls the behavior during
    failure. Useful for multiruns, saving info about the crash, etc.

    :param cfg: DictConfig configuration composed by Hydra.
    :return: Tuple[dict, dict] with metrics and dict with all instantiated objects.
    """
    assert cfg.ckpt_path

    log.info(f"Instantiating datamodule <{cfg.data._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data)

    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    log.info("Instantiating loggers...")
    logger: List[Logger] = instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, logger=logger)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Logging hyperparameters!")
        log_hyperparameters(object_dict)

    log.info("Starting testing!")
    trainer.test(model=model, datamodule=datamodule, ckpt_path=cfg.ckpt_path)

    # for predictions use trainer.predict(...)
    # predictions = trainer.predict(model=model, dataloaders=dataloaders, ckpt_path=cfg.ckpt_path)

    metric_dict = trainer.callback_metrics

    return metric_dict, object_dict


def evaluate_all(
    root_dir: str = "logs.multi_task/logs.h5/repeat/pretrained_False",
    device: str | None = None,
) -> None:
    root = Path(root_dir)
    if not root.exists():
        log.error(f"Root directory {root_dir} does not exist")
        return

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"Using device: {device}")

    log.info("Setting up data module...")
    datamodule = SeedLMDBModule(**DATA_KWARGS)
    datamodule.setup("test")
    test_loader = datamodule.test_dataloader()
    log.info(f"Test loader ready: {len(test_loader)} batches")

    for model_dir in sorted(root.iterdir()):
        if not model_dir.is_dir():
            continue
        model_name = model_dir.name
        model_cls = MODEL_CLASS_MAP.get(model_name)
        if model_cls is None:
            log.warning(f"Unknown model: {model_name}, skipping")
            continue

        for variant_dir in sorted(model_dir.iterdir()):
            if not variant_dir.is_dir():
                continue
            variant = variant_dir.name
            arch = f"{model_name}_{variant}"

            for seed_dir in sorted(variant_dir.iterdir()):
                if not seed_dir.is_dir():
                    continue

                ckpt_path = seed_dir / "checkpoints" / "last.ckpt"
                output_path = seed_dir / "checkpoints" / "eval_test.json"

                if not ckpt_path.exists():
                    log.warning(f"Checkpoint not found: {ckpt_path}, skipping")
                    continue

                log.info(f"Evaluating {model_name}/{variant}/seed={seed_dir.name}")

                model = model_cls(
                    arch=arch,
                    optimizer=optim.AdamW,
                    **FIXED_PARAMS,
                )

                checkpoint = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
                model.load_state_dict(checkpoint["state_dict"])
                model.to(device)
                model.eval()

                y_true_f, y_pred_f = [], []
                y_true_g, y_pred_g = [], []
                y_true_s, y_pred_s = [], []

                with torch.no_grad():
                    for batch in test_loader:
                        x, y_f, y_g, y_s = [b.to(device) for b in batch]
                        logits = model(x)
                        y_true_f.extend(y_f.cpu().tolist())
                        y_pred_f.extend(logits["family"].argmax(-1).cpu().tolist())
                        y_true_g.extend(y_g.cpu().tolist())
                        y_pred_g.extend(logits["genus"].argmax(-1).cpu().tolist())
                        y_true_s.extend(y_s.cpu().tolist())
                        y_pred_s.extend(logits["species"].argmax(-1).cpu().tolist())

                results = {
                    "family": {"y_true": y_true_f, "y_pred": y_pred_f},
                    "genus": {"y_true": y_true_g, "y_pred": y_pred_g},
                    "species": {"y_true": y_true_s, "y_pred": y_pred_s},
                }

                with open(output_path, "w") as f:
                    json.dump(results, f)

                acc_f = sum(1 for t, p in zip(y_true_f, y_pred_f) if t == p) / len(y_true_f)
                acc_g = sum(1 for t, p in zip(y_true_g, y_pred_g) if t == p) / len(y_true_g)
                acc_s = sum(1 for t, p in zip(y_true_s, y_pred_s) if t == p) / len(y_true_s)
                log.info(
                    f"  Family: {acc_f:.4f} | Genus: {acc_g:.4f} | Species: {acc_s:.4f}"
                )

                del model


@hydra.main(version_base="1.3", config_path="../configs", config_name="eval.yaml")
def main(cfg: DictConfig) -> None:
    """Main entry point for evaluation.

    :param cfg: DictConfig configuration composed by Hydra.
    """
    # apply extra utilities
    # (e.g. ask for tags if none are provided in cfg, print cfg tree, etc.)
    extras(cfg)

    evaluate(cfg)


if __name__ == "__main__":
    import sys

    if "--batch-dir" in sys.argv:
        idx = sys.argv.index("--batch-dir")
        root_dir = sys.argv[idx + 1] if idx + 1 < len(sys.argv) else "logs.multi_task/logs.h5/repeat/pretrained_False"
        evaluate_all(root_dir)
    else:
        main()
