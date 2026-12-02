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


## Results

 `results/v2/cross_grid.csv`   Accuracy and macro-F1 for each model, training domain and test domain  
  `results/v2/main_table.csv`   Lab, field, background-swap and reliability metrics  
  `results/v2/plantdoc_cv/`   PlantDoc 5-fold results and significance tests  
  `results/v2/fig_*.png`   Report figures  
  `results/v1/`   Baseline experiments that motivated the study  

## Repository layout

```text
configs/     experiment configurations
notebooks/   demo of the data, a trained model and its errors
results/     metrics tables and figures
scripts/     data download and pipeline scripts
src/         datasets, models, training and evaluation
tests/       unit tests
```
