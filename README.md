# OpenSeed-MS

Large-scale multispectral recognition of grass seeds: implications for ecological restoration and germplasm resource management

## Overview

Mult-task taxonimic level large-scale grass seed identification.

![TOC art](images/TOC_Art.png)

## Training

```
python src/repeat.py \
    experiment=default_rgb \
    dataset_name=rgb \
    paths.data_dir=data/datasets \
    model=vit \
    model_name=vit \
    model_version=b \
    warmup_iters=5 \
    cosine_iters=50 \
    keep_iters=10 \
    warmup_factor=0.1 \
    eta_min_factor=0.01 \
    trainer.max_epochs=100 \
    model.optimizer.weight_decay=0.01 \
    batch_size=128 \
    trainer.devices='auto' \
    lr=0.0005 \
    seed=3407
```

Run `python src/train --help` for more options

## Citation

TODO: add citation
