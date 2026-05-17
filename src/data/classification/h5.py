import io
from pathlib import Path
from typing import Any, Callable

import h5py
import lmdb
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.v2 as v2
from torch import Tensor

from src.data.classification.base import _DataModule, _Dataset
from src.data.classification.modules import MinMaxNormalize, NormalizeH5, Resize


class SeedH5(_Dataset):
    def __getitem__(self, index: int) -> tuple[Tensor, int] | tuple[Tensor, int, int, int]:
        img_path = self.get_image_path(index)
        # C, H, W
        with open(img_path, "rb") as f:
            content = f.read()
        fin = h5py.File(io.BytesIO(content), "r")
        img: Any = fin["pixel_values"]
        img = torch.from_numpy(np.asarray(img, dtype=np.float32))
        fin.close()
        if self.transform:
            img = self.transform(img)
        if self.multi_task:
            return img, self.labels_family[index], self.labels_genus[index], self.labels[index]
        return img, self.labels[index]


class SeedH5Module(_DataModule):
    @property
    def post_transform(self) -> list[Callable[..., Any] | nn.Module]:
        if self.norm_mean and self.norm_std:
            return [
                NormalizeH5(
                    mean=self.norm_mean,
                    std=self.norm_std,
                ),
            ]
        return [MinMaxNormalize(global_reduce=False)]

    def setup(self, stage: str) -> None:
        self.ds_train = SeedH5(
            self.path_train,
            base_dirs=self.base_dirs,
            base_dirs_sampling=self.base_dirs_sampling[0],
            transform=v2.Compose([Resize(self.max_size)] + self.post_transform),
            max_size=self.max_size,
            multi_task=self.multi_task,
        )
        self.ds_val = SeedH5(
            self.path_val,
            base_dirs=self.base_dirs,
            base_dirs_sampling=self.base_dirs_sampling[1],
            transform=v2.Compose([Resize(self.max_size)] + self.post_transform),
            max_size=self.max_size,
            multi_task=self.multi_task,
        )
        self.ds_test = SeedH5(
            self.path_test,
            base_dirs=self.base_dirs,
            base_dirs_sampling=self.base_dirs_sampling[2],
            transform=v2.Compose([Resize(self.max_size)] + self.post_transform),
            max_size=self.max_size,
            multi_task=self.multi_task,
        )

        self.class_names = self.class_names or self.ds_train.class_names


class SeedLMDB(_Dataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert len(self.base_dirs) == 1, "Expect only 1 dir for LMDB"
        self._lmdb = None
        self._lmdb_path = self.base_dirs[0]

    @property
    def lmdb(self):
        if self._lmdb is None:
            self._lmdb = lmdb.open(
                self._lmdb_path,
                subdir=True,
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
            )
        return self._lmdb

    def __getitem__(self, index: int) -> tuple[Tensor, int] | tuple[Tensor, int, int, int]:
        img_name = Path(self.img_names[index]).name

        with self.lmdb.begin(write=False) as txn:
            content = txn.get(img_name.encode("utf-8"))
            if content is None:
                raise KeyError(f"Key {img_name} not found in LMDB {self.base_dirs[0]}")

        fin = h5py.File(io.BytesIO(content), "r")
        img: Any = fin["pixel_values"]
        img = torch.from_numpy(np.asarray(img, dtype=np.float32))
        fin.close()

        if self.transform:
            img = self.transform(img)

        if self.multi_task:
            return img, self.labels_family[index], self.labels_genus[index], self.labels[index]
        return img, self.labels[index]


class SeedLMDBModule(_DataModule):
    @property
    def post_transform(self) -> list[Callable[..., Any] | nn.Module]:
        if self.norm_mean and self.norm_std:
            return [
                NormalizeH5(
                    mean=self.norm_mean,
                    std=self.norm_std,
                ),
            ]
        return [MinMaxNormalize(global_reduce=False)]

    def setup(self, stage: str) -> None:
        self.ds_train = SeedLMDB(
            self.path_train,
            base_dirs=self.base_dirs,
            base_dirs_sampling=self.base_dirs_sampling[0],
            transform=v2.Compose([Resize(self.max_size)] + self.post_transform),
            max_size=self.max_size,
            multi_task=self.multi_task,
        )
        self.ds_val = SeedLMDB(
            self.path_val,
            base_dirs=self.base_dirs,
            base_dirs_sampling=self.base_dirs_sampling[1],
            transform=v2.Compose([Resize(self.max_size)] + self.post_transform),
            max_size=self.max_size,
            multi_task=self.multi_task,
        )
        self.ds_test = SeedLMDB(
            self.path_test,
            base_dirs=self.base_dirs,
            base_dirs_sampling=self.base_dirs_sampling[2],
            transform=v2.Compose([Resize(self.max_size)] + self.post_transform),
            max_size=self.max_size,
            multi_task=self.multi_task,
        )

        self.class_names = self.class_names or self.ds_train.class_names
