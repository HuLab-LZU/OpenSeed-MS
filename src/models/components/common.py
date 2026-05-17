import json
from pathlib import Path
from typing import Callable, Dict, Sequence, Tuple

import lightning as L
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import torchmetrics as tm
from lightning.pytorch.utilities.types import OptimizerConfig, OptimizerLRSchedulerConfig

from src.utils import RankedLogger

ev_logger = RankedLogger(__name__, rank_zero_only=True)


class SeedModelBase(L.LightningModule):
    def __init__(
        self,
        optimizer: Callable[..., optim.Optimizer],
        scheduler: Callable[..., optim.lr_scheduler.LRScheduler] | None = None,
        in_channels: int = 3,
        num_classes: int = 656,
        img_size: Tuple[int, int] = (224, 224),
        scheduler_args: Dict | None = None,
        compile: bool = False,
    ):
        super().__init__()

        self.optimizer_func = optimizer
        self.scheduler_func = scheduler
        self.num_classes = num_classes
        self.scheduler_args = scheduler_args or {}

        self.train_acc = tm.Accuracy(
            task="multiclass",
            num_classes=num_classes,
            average="macro",
        )

        self.val_acc = tm.Accuracy(
            task="multiclass",
            num_classes=num_classes,
            average="macro",
        )
        self.val_acc_3 = tm.Accuracy(
            task="multiclass",
            num_classes=num_classes,
            average="macro",
            top_k=3,
        )

        self.is_compile = compile

        # self.val_precision = tm.Precision(
        #     task="multiclass",
        #     num_classes=num_classes,
        #     average="macro",
        # )

        # self.val_recall = tm.Recall(
        #     task="multiclass",
        #     num_classes=num_classes,
        #     average="macro",
        # )

        # self.val_f1 = tm.F1Score(
        #     task="multiclass",
        #     num_classes=num_classes,
        #     average="macro",
        # )

        # self.val_pr_curve = tm.PrecisionRecallCurve(
        #     task="multiclass",
        #     num_classes=num_classes,
        #     average="macro",
        # )

        # # self.val_roc = tm.ROc

        self.cm = tm.ConfusionMatrix(
            task="multiclass",
            num_classes=num_classes,
        )

        self.val_acc_best = tm.MaxMetric()

        # batch size of 8N is required for fp8 training
        self.example_input_array = torch.randn(8, in_channels, img_size[0], img_size[1])

    def setup(self, stage: str):
        """Lightning hook that is called at the beginning of fit (train + validate), validate,
        test, or predict.

        This is a good hook when you need to build models dynamically or adjust something about
        them. This hook is called on every process when using DDP.

        :param stage: Either `"fit"`, `"validate"`, `"test"`, or `"predict"`.
        """
        # if self.hparams.get("compile", None) and stage == "fit":
        if self.is_compile and stage == "fit":
            self.model = torch.compile(self.model)  # type: ignore

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.model(x)

    def on_train_start(self) -> None:
        """Lightning hook that is called when training begins."""
        # by default lightning executes validation step sanity checks before training starts,
        # so it's worth to make sure validation metrics don't store results from these checks

        self.val_acc.reset()
        self.val_acc_best.reset()

    def training_step(self, batch, batch_idx):
        x: torch.Tensor
        y: torch.Tensor
        x, y = batch
        logits: torch.Tensor = self(x)
        loss = F.cross_entropy(logits, y)
        probs = F.softmax(logits, dim=-1)

        self.train_acc(probs, y)
        self.log("train_loss", loss)
        self.log("train_acc", self.train_acc)
        return loss

    def on_train_epoch_end(self) -> None:
        return super().on_train_epoch_end()
        logger = self.logger.experiment  # type: ignore
        for name, param in self.named_parameters():
            if name.startswith("model"):
                logger.add_histogram(name, param, self.global_step)
                if param.requires_grad and param.grad is not None:
                    logger.add_histogram(f"{name}_grad", param.grad, self.global_step)

    def validation_step(self, batch, batch_idx):
        x: torch.Tensor
        y: torch.Tensor
        x, y = batch
        logits: torch.Tensor = self(x)
        loss = F.cross_entropy(logits, y)
        probs = F.softmax(logits, dim=-1)  # (B, num_classes)
        self.val_acc(probs, y)
        self.val_acc_3(probs, y)
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", self.val_acc, prog_bar=True)
        self.log("val_acc_top3", self.val_acc_3)

        self.cm(probs.argmax(dim=-1), y)
        return loss

    def on_validation_epoch_end(self) -> None:
        "Lightning hook that is called when a validation epoch ends."
        self.log_confusion_matrix(confmat_name=f"confmat_val_{self.global_step}")
        acc = self.val_acc.compute()  # get current val acc
        self.val_acc_best(acc)  # update best so far val acc
        # log `val_acc_best` as a value through `.compute()` method, instead of as a metric object
        # otherwise metric would be reset by lightning after each epoch
        self.log("val_acc_best", self.val_acc_best.compute(), prog_bar=True)

    def test_step(self, batch, batch_idx):
        x: torch.Tensor
        y: torch.Tensor
        x, y = batch
        logits: torch.Tensor = self(x)
        loss = F.cross_entropy(logits, y)
        probs = F.softmax(logits, dim=-1)
        self.val_acc(probs, y)
        self.val_acc_3(probs, y)
        self.log("test_loss", loss)
        self.log("test_acc", self.val_acc)
        self.log("test_acc_top3", self.val_acc_3)

        self.cm(probs.argmax(dim=-1), y)
        return loss

    def on_test_epoch_end(self) -> None:
        self.log_confusion_matrix(confmat_name="confmat_test")
        ev_logger.info(f"Confusion matrix saved to {self.trainer.log_dir}/confmat_test.csv")

    def log_confusion_matrix(
        self,
        class_names: Sequence[str] | None = None,
        confmat_name: str | None = None,
    ):
        confmat: torch.Tensor = self.cm.confmat.cpu().detach().numpy()  # type: ignore
        fields = class_names or [f"{i}" for i in range(self.num_classes)]
        np.savetxt(
            f"{self.trainer.log_dir}/{confmat_name}.csv",
            confmat,
            fmt="%d",
            delimiter=",",
            header=",".join(fields),
        )

        # table = PrettyTable(fields)
        # for i, row in enumerate(confmat):
        #     table.add_row([f"{i}", *[f"{j:.0f}" for j in row]])
        # print(self.trainer.log_dir)
        # writer: SummaryWriter = self.logger.experiment  # type: ignore
        # writer.add_text("test_confusion", table.get_html_string(), self.global_step)  # type: ignore
        # table.get_csv_string()
        # fig = sns.heatmap(
        #     confmat.cpu().detach().numpy(),
        #     annot=False,
        #     cmap="Blues",
        # ).get_figure()
        # fig.tight_layout()  # type: ignore
        ...

    def configure_optimizers(self) -> OptimizerConfig | OptimizerLRSchedulerConfig:
        """Choose what optimizers and learning-rate schedulers to use in your optimization.
        Normally you'd need one. But in the case of GANs or similar you might have multiple.

        Examples:
            https://lightning.ai/docs/pytorch/latest/common/lightning_module.html#configure-optimizers

        :return: A dict containing the configured optimizers and learning-rate schedulers to be used for training.
        """
        assert self.trainer.model is not None, "Model not found!"
        optimizer = self.optimizer_func(params=self.trainer.model.parameters())
        if self.scheduler_func is None:
            return {"optimizer": optimizer}

        scheduler = self.scheduler_func(optimizer=optimizer)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": self.scheduler_args.get("monitor", None) or "val_loss",
                "interval": self.scheduler_args.get("interval", None) or "epoch",
                "frequency": self.scheduler_args.get("frequency", None) or 1,
            },
        }

    # def get_progress_bar_dict(self):
    #     tqdm_dict = super().get_progress_bar_dict()
    #     tqdm_dict.pop("v_num", None)
    #     return tqdm_dict


class SeedMultiTaskModelBase(L.LightningModule):
    """
    Multi-task classification base model for predicting Family, Genus, and Species simultaneously.
    """

    def __init__(
        self,
        optimizer: Callable[..., optim.Optimizer],
        scheduler: Callable[..., optim.lr_scheduler.LRScheduler] | None = None,
        in_channels: int = 3,
        num_classes_family: int = 0,
        num_classes_genus: int = 0,
        num_classes_species: int = 0,
        img_size: tuple[int, int] = (224, 224),
        scheduler_args: dict | None = None,
        compile: bool = False,
        loss_weights: tuple[float, float, float] = (
            0.2,
            0.3,
            0.5,
        ),  # (family, genus, species)
    ):
        super().__init__()
        self.optimizer_func = optimizer
        self.scheduler_func = scheduler

        self.num_classes_family = num_classes_family
        self.num_classes_genus = num_classes_genus
        self.num_classes_species = num_classes_species

        ev_logger.info(f"Num classes: {num_classes_family=}, {num_classes_genus=}, {num_classes_species=}")

        self.scheduler_args = scheduler_args or {}
        self.loss_weights = loss_weights

        # Metrics for family
        self.train_acc_family = tm.Accuracy(
            task="multiclass", num_classes=num_classes_family, average="macro"
        )
        self.val_acc_family = tm.Accuracy(task="multiclass", num_classes=num_classes_family, average="macro")
        self.test_acc_family = tm.Accuracy(task="multiclass", num_classes=num_classes_family, average="macro")

        # Metrics for genus
        self.train_acc_genus = tm.Accuracy(task="multiclass", num_classes=num_classes_genus, average="macro")
        self.val_acc_genus = tm.Accuracy(task="multiclass", num_classes=num_classes_genus, average="macro")
        self.test_acc_genus = tm.Accuracy(task="multiclass", num_classes=num_classes_genus, average="macro")

        # Metrics for species
        self.train_acc_species = tm.Accuracy(
            task="multiclass", num_classes=num_classes_species, average="macro"
        )
        self.val_acc_species = tm.Accuracy(
            task="multiclass", num_classes=num_classes_species, average="macro"
        )
        self.test_acc_species = tm.Accuracy(
            task="multiclass", num_classes=num_classes_species, average="macro"
        )
        self.val_acc_3_species = tm.Accuracy(
            task="multiclass", num_classes=num_classes_species, average="macro", top_k=3
        )
        self.test_acc_3_species = tm.Accuracy(
            task="multiclass", num_classes=num_classes_species, average="macro", top_k=3
        )
        self.val_acc_best_species = tm.MaxMetric()

        self.is_compile = compile
        self.example_input_array = torch.randn(8, in_channels, img_size[0], img_size[1])

        # Prediction collectors for test (populated during test_step, saved in on_test_epoch_end)
        self.test_y_true_family: list = []
        self.test_y_pred_family: list = []
        self.test_y_true_genus: list = []
        self.test_y_pred_genus: list = []
        self.test_y_true_species: list = []
        self.test_y_pred_species: list = []

        # Prediction collectors for validation (populated during validation_step,
        # saved in on_validation_epoch_end when validate() is called explicitly)
        self.val_y_true_family: list = []
        self.val_y_pred_family: list = []
        self.val_y_true_genus: list = []
        self.val_y_pred_genus: list = []
        self.val_y_true_species: list = []
        self.val_y_pred_species: list = []

    def setup(self, stage: str):
        if self.is_compile and stage == "fit":
            self.backbone = torch.compile(self.backbone)

    def load_state_dict(self, state_dict, strict=True):
        if not self.is_compile:
            return super().load_state_dict(state_dict, strict=strict)
        new_state_dict = {}
        for key, value in state_dict.items():
            new_key = key.replace("_orig_mod.", "", 1)
            new_state_dict[new_key] = value
        return super().load_state_dict(new_state_dict, strict=strict)

    def forward(self, x: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        raise NotImplementedError("Subclasses must implement forward")

    def on_train_start(self) -> None:
        self.val_acc_family.reset()
        self.val_acc_genus.reset()
        self.val_acc_species.reset()
        self.val_acc_best_species.reset()

    def _compute_loss_and_metrics(self, logits_dict, y_dict, stage="train"):
        logits_f, logits_g, logits_s = (
            logits_dict["family"],
            logits_dict["genus"],
            logits_dict["species"],
        )
        y_f, y_g, y_s = y_dict["family"], y_dict["genus"], y_dict["species"]

        loss_f = F.cross_entropy(logits_f, y_f)
        loss_g = F.cross_entropy(logits_g, y_g)
        loss_s = F.cross_entropy(logits_s, y_s)

        wf, wg, ws = self.loss_weights
        total_loss = wf * loss_f + wg * loss_g + ws * loss_s

        probs_f = F.softmax(logits_f, dim=-1)
        probs_g = F.softmax(logits_g, dim=-1)
        probs_s = F.softmax(logits_s, dim=-1)

        acc_f = getattr(self, f"{stage}_acc_family")(probs_f, y_f)
        acc_g = getattr(self, f"{stage}_acc_genus")(probs_g, y_g)
        acc_s = getattr(self, f"{stage}_acc_species")(probs_s, y_s)

        self.log(f"{stage}_loss", total_loss, prog_bar=True)
        self.log(f"{stage}_loss_family", loss_f)
        self.log(f"{stage}_loss_genus", loss_g)
        self.log(f"{stage}_loss_species", loss_s)
        self.log(f"{stage}_acc_family", acc_f)
        self.log(f"{stage}_acc_genus", acc_g)
        self.log(f"{stage}_acc_species", acc_s, prog_bar=True)

        self.log(f"{stage}_acc", acc_f * wf + acc_g * wg + acc_s * ws, prog_bar=True)

        if stage in ["val", "test"]:
            acc_3_s = getattr(self, f"{stage}_acc_3_species")(probs_s, y_s)
            self.log(f"{stage}_acc_top3_species", acc_3_s)

        return total_loss

    def training_step(self, batch, batch_idx):
        x, y_f, y_g, y_s = batch
        logits_dict = self(x)
        y_dict = {"family": y_f, "genus": y_g, "species": y_s}
        return self._compute_loss_and_metrics(logits_dict, y_dict, stage="train")

    def validation_step(self, batch, batch_idx):
        x, y_f, y_g, y_s = batch
        logits_dict = self(x)
        y_dict = {"family": y_f, "genus": y_g, "species": y_s}
        loss = self._compute_loss_and_metrics(logits_dict, y_dict, stage="val")

        self.val_y_true_family.extend(y_f.cpu().tolist())
        self.val_y_pred_family.extend(logits_dict["family"].argmax(-1).cpu().tolist())
        self.val_y_true_genus.extend(y_g.cpu().tolist())
        self.val_y_pred_genus.extend(logits_dict["genus"].argmax(-1).cpu().tolist())
        self.val_y_true_species.extend(y_s.cpu().tolist())
        self.val_y_pred_species.extend(logits_dict["species"].argmax(-1).cpu().tolist())

        return loss

    def on_validation_epoch_end(self) -> None:
        acc = self.val_acc_species.compute()
        self.val_acc_best_species(acc)
        self.log("val_acc_best_species", self.val_acc_best_species.compute(), prog_bar=True)

        if self.trainer.state.fn == "validate":
            self._save_val_predictions()

    def on_validation_start(self) -> None:
        self.val_y_true_family.clear()
        self.val_y_pred_family.clear()
        self.val_y_true_genus.clear()
        self.val_y_pred_genus.clear()
        self.val_y_true_species.clear()
        self.val_y_pred_species.clear()

    def on_test_start(self) -> None:
        self.test_y_true_family.clear()
        self.test_y_pred_family.clear()
        self.test_y_true_genus.clear()
        self.test_y_pred_genus.clear()
        self.test_y_true_species.clear()
        self.test_y_pred_species.clear()

    def test_step(self, batch, batch_idx):
        x, y_f, y_g, y_s = batch
        logits_dict = self(x)
        y_dict = {"family": y_f, "genus": y_g, "species": y_s}
        loss = self._compute_loss_and_metrics(logits_dict, y_dict, stage="test")

        self.test_y_true_family.extend(y_f.cpu().tolist())
        self.test_y_pred_family.extend(logits_dict["family"].argmax(-1).cpu().tolist())
        self.test_y_true_genus.extend(y_g.cpu().tolist())
        self.test_y_pred_genus.extend(logits_dict["genus"].argmax(-1).cpu().tolist())
        self.test_y_true_species.extend(y_s.cpu().tolist())
        self.test_y_pred_species.extend(logits_dict["species"].argmax(-1).cpu().tolist())

        return loss

    def on_test_epoch_end(self) -> None:
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            world_size = torch.distributed.get_world_size()
            for attr in [
                "test_y_true_family",
                "test_y_pred_family",
                "test_y_true_genus",
                "test_y_pred_genus",
                "test_y_true_species",
                "test_y_pred_species",
            ]:
                gathered = [None] * world_size
                torch.distributed.all_gather_object(gathered, getattr(self, attr))
                merged = [x for sublist in gathered for x in sublist]  # type: ignore
                setattr(self, attr, merged)

        if not self.trainer.is_global_zero:
            return

        ckpt_cb = self.trainer.checkpoint_callback
        if ckpt_cb is not None and hasattr(ckpt_cb, "best_model_path") and ckpt_cb.best_model_path:  # type: ignore
            save_dir = Path(ckpt_cb.best_model_path).parent  # type: ignore
        elif self.trainer.log_dir:
            save_dir = Path(self.trainer.log_dir) / "checkpoints"
        else:
            save_dir = Path(self.trainer.default_root_dir) / "checkpoints"
        save_dir.mkdir(parents=True, exist_ok=True)

        results = {
            "family": {"y_true": self.test_y_true_family, "y_pred": self.test_y_pred_family},
            "genus": {"y_true": self.test_y_true_genus, "y_pred": self.test_y_pred_genus},
            "species": {"y_true": self.test_y_true_species, "y_pred": self.test_y_pred_species},
        }
        output_path = save_dir / "eval_test.json"
        with open(output_path, "w") as f:
            json.dump(results, f)

        acc_f = sum(1 for t, p in zip(self.test_y_true_family, self.test_y_pred_family) if t == p) / max(
            len(self.test_y_true_family), 1
        )
        acc_g = sum(1 for t, p in zip(self.test_y_true_genus, self.test_y_pred_genus) if t == p) / max(
            len(self.test_y_true_genus), 1
        )
        acc_s = sum(1 for t, p in zip(self.test_y_true_species, self.test_y_pred_species) if t == p) / max(
            len(self.test_y_true_species), 1
        )
        ev_logger.info(
            f"Saved eval_test.json | Family: {acc_f:.4f} | Genus: {acc_g:.4f} | Species: {acc_s:.4f}  -> {output_path}"
        )

    def _save_val_predictions(self) -> None:
        ckpt_cb = self.trainer.checkpoint_callback
        if ckpt_cb is not None and hasattr(ckpt_cb, "best_model_path") and ckpt_cb.best_model_path:
            save_dir = Path(ckpt_cb.best_model_path).parent
        elif self.trainer.log_dir:
            save_dir = Path(self.trainer.log_dir) / "checkpoints"
        else:
            save_dir = Path(self.trainer.default_root_dir) / "checkpoints"
        save_dir.mkdir(parents=True, exist_ok=True)

        results = {
            "family": {"y_true": self.val_y_true_family, "y_pred": self.val_y_pred_family},
            "genus": {"y_true": self.val_y_true_genus, "y_pred": self.val_y_pred_genus},
            "species": {"y_true": self.val_y_true_species, "y_pred": self.val_y_pred_species},
        }
        output_path = save_dir / "eval_val.json"
        with open(output_path, "w") as f:
            json.dump(results, f)

        acc_f = sum(1 for t, p in zip(self.val_y_true_family, self.val_y_pred_family) if t == p) / max(
            len(self.val_y_true_family), 1
        )
        acc_g = sum(1 for t, p in zip(self.val_y_true_genus, self.val_y_pred_genus) if t == p) / max(
            len(self.val_y_true_genus), 1
        )
        acc_s = sum(1 for t, p in zip(self.val_y_true_species, self.val_y_pred_species) if t == p) / max(
            len(self.val_y_true_species), 1
        )
        ev_logger.info(
            f"Saved eval_val.json | Family: {acc_f:.4f} | Genus: {acc_g:.4f} | Species: {acc_s:.4f}  -> {output_path}"
        )

    def configure_optimizers(self) -> OptimizerConfig | OptimizerLRSchedulerConfig:
        assert self.trainer.model is not None, "Model not found!"
        optimizer = self.optimizer_func(params=self.trainer.model.parameters())
        if self.scheduler_func is None:
            return {"optimizer": optimizer}

        scheduler = self.scheduler_func(optimizer=optimizer)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": self.scheduler_args.get("monitor", None) or "val_loss",
                "interval": self.scheduler_args.get("interval", None) or "epoch",
                "frequency": self.scheduler_args.get("frequency", None) or 1,
            },
        }
