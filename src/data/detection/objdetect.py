from typing import Any, Callable, Dict, List, Sequence, Tuple

# import lightning as L
import cv2 as cv
import einops as eo
import h5py
import numpy as np
import torch
import torchvision.transforms.v2 as v2

# import torch.nn as nn
# import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler



# TODO
class Objdetect(Dataset): ...


# TODO:
class Segmentation(Dataset): ...


# if __name__ == "__main__":
#     datamodule = SpectralDataModule(
#         path_train="/home/rainy/dev/seeds_seg/data/dataset/seeds_h5/classification_train_656_h5.json",
#         path_val="/home/rainy/dev/seeds_seg/data/dataset/seeds_h5/classification_train_656_h5.json",
#         path_test="/home/rainy/dev/seeds_seg/data/dataset/seeds_h5/classification_train_656_h5.json",
#         base_dir="/home/rainy/dev/seeds_seg/data/dataset/seeds_h5/images",
#     )
#     datamodule.setup("fit")
#     # print(next(enumerate(datamodule.val_dataloader())))
