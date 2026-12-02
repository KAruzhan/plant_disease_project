CSCI 794, Term project.

This project compares CNNs and Vision Transformers for plant-disease classification under lab-to-field shift. Models are trained on PlantVillage (lab images) and PlantDoc (field images), then tested on both datasets using the 27 classes they share.

## Setup

Requirements: Linux, Python 3.11, [uv](https://docs.astral.sh/uv/), Git, Make, and an NVIDIA GPU for training.

```bash
make setup   # create .venv and install the pinned dependencies
make test    # run the unit tests (no datasets needed)
```

Without uv, install the same dependencies with pip:

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
```

## Data

```bash
make data      # download all datasets at pinned revisions (~7 GB)
make prepare   # build splits, leaf masks and PlantDoc folds
```

To download only some datasets: `.venv/bin/python scripts/download_data.py --only plantdoc dtd`.

## Train and evaluate

```bash
make train      # train every model (GPU, resumable; finished runs are skipped)
make evaluate   # evaluate the models and build all tables and figures
```

Or run the whole pipeline (`data`, `prepare`, `train`, `evaluate`) with one command:

```bash
make all
```

## Checkpoints

The final checkpoints are attached to the [`v1.0` release](https://github.com/KAruzhan/plant_disease_project/releases/tag/v1.0). Download them and check their SHA-256 hashes with:

```bash
make checkpoints
```

This saves them to `artifacts/checkpoints/` (it uses the GitHub CLI if installed, otherwise `curl`). `artifacts/checkpoints/MANIFEST.json` lists each file's source run, hash and test metrics.

| File | Training |
|---|---|
| `pv_bg_<model>.pt` | PlantVillage with background randomization, seed 42 |
| `pd_<model>.pt` | PlantDoc fine-tuning from ImageNet weights, fold 0 |

`<model>` is one of `resnet18`, `resnet50`, `convnext_tiny`, `deit_small` or `swin_tiny`. To classify a leaf image:

```bash
.venv/bin/python -m src.predict --checkpoint artifacts/checkpoints/pv_bg_swin_tiny.pt path/to/leaf.jpg
```

## Reproducibility

- Dependencies are pinned in `requirements.txt` (and `requirements-dev.txt` for tests and linting).
- Random seeds are fixed (`seed: 42` in `configs/`). `set_seed` in `src/utils.py` seeds Python, NumPy and PyTorch (CPU and CUDA). Data splits and PlantDoc folds also use seed 42. Repeated PlantVillage runs use seeds 42, 43 and 44.
- Dataset downloads are pinned to fixed revisions.
- GPU training is not bit-for-bit deterministic, so retrained metrics can differ slightly from the reported ones.

## Results

| Path | Contents |
|---|---|
| `results/v2/cross_grid.csv` | Accuracy and macro-F1 for each model, training domain and test domain |
| `results/v2/main_table.csv` | Lab, field, background-swap and reliability metrics |
| `results/v2/plantdoc_cv/` | PlantDoc 5-fold results and significance tests |
| `results/v2/fig_*.png` | Report figures |
| `results/v1/` | Baseline experiments that motivated the study |
| `logs/` | Pipeline and training summary logs |

## Repository layout

```text
artifacts/   checkpoint manifest (checkpoints are in the v1.0 release)
configs/     experiment configurations
logs/        pipeline and training summary logs
notebooks/   demo of the data, a trained model and its errors
results/     metrics tables and figures
scripts/     data download and pipeline scripts
src/         datasets, models, training and evaluation
tests/       unit tests
```

## License

The code is released under the MIT License (see `LICENSE`). Each dataset keeps its own license. Pretrained weights come from torchvision and timm under their own licenses.
