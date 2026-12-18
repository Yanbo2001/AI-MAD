# Reproducing the AI-MAD analyses

[Study walkthrough](../notebooks/01_AI_MAD_walkthrough.ipynb) · [Steel example](../notebooks/02_quick_example.ipynb) · [Methods](methodology.md) · [Data dictionary](data_dictionary.md)

## Installation

Open the root directory of the cloned repository and create a Python 3.11 or 3.12 environment. With an editable installation, AI-MAD reads its data and configuration files directly from this directory.

```bash
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in bash. Then install the dependencies and start Jupyter if desired.

```bash
python -m pip install -e ".[notebook,test]"
python -m jupyter lab
```

For a standard installation, use `python -m pip install .`. The package includes the configurations, datasets and reference tables. Runs are saved under `results/runs/` in the current working directory. To use a separate copy of the study files, set `AI_MAD_ROOT` to the directory containing `configs/`, `data/` and `results/reference/` before starting Python.

## Reported results

The [metrics table](../results/reference/reported_metrics.csv) contains the values printed in Extended Data Figs. 2–5. The [experimental alloys](../results/reference/experimental_alloys.csv) come from Supplementary Table 2. The study walkthrough recalculates SDI and the strength–ductility product from the mean UTS and UE for [88 processing conditions](../results/reference/processing_conditions.csv) in Supplementary Tables 4–8.

## Running the notebooks

Run the cells in order, starting with the first cell. Each model combines predictions from 100 neural networks. Each round of simulated annealing evaluates 1,000 candidate compositions. The two notebooks share the models used to evaluate SDI predictions for steel and to design steels in round 1. The walkthrough also evaluates the other seven models, runs rounds 2 and 3 and screens three groups of steels for a target SDI.

| Entry point | Default results directory |
| --- | --- |
| [01 · Study walkthrough](../notebooks/01_AI_MAD_walkthrough.ipynb) | `results/runs/notebooks/walkthrough/` |
| [02 · Steel example](../notebooks/02_quick_example.ipynb) | `results/runs/notebooks/walkthrough/` |
| Command line, including `python -m ai_mad demo` | `results/runs/` |

By default, the notebooks train the networks with TensorFlow/Keras on the first run. Later runs check the saved training data, settings and weights before reusing the models. The command-line demo trains two networks per model and saves its results separately.

### Train the neural networks on a GPU using CUDA

For the results shown in the notebooks, we trained the networks on a GPU using the [CUDA training method](../scripts/train_cuda.py) and made predictions using TensorFlow 2.18.1 and Keras. Training used Keras 3.15.1, PyTorch 2.6.0, CUDA 12.4 and 32-bit floating-point arithmetic.

The script uses five-fold cross-validation repeated 20 times. For efficiency, it processes 10 folds from these repetitions in parallel. Each fold trains six networks, each with its own weights, Adam optimizer state, validation loss and early stopping criterion. The script sets a random seed for shuffling and dropout at the start of each batch of 10 folds. Different software or hardware can change predictions and candidate rankings.

To train on a GPU, install a CUDA-enabled version of PyTorch in the project environment. From the repository root, run the following command before starting the notebooks.

```bash
python scripts/train_cuda.py
```

For the steel example alone, use `python scripts/train_cuda.py --task steel-SDI design-1`. Repeat the same command to resume an interrupted fit. The notebooks verify the training data, model settings, validation folds and weight checksums before loading a completed ensemble.

## Recomputed results

Use the commands below to train the models, save their weights and calculate prediction errors. For model evaluation, the code uses the training data to calculate the standard deviations of UTS and UE. It uses all measurements in the [selected reference groups](methodology.md#sdi-calculation) to estimate the common orientation of the ellipses. The original model weights, random seeds and complete search histories from the study are unavailable. Predictions may therefore differ when the networks are retrained.

### Command-line demo

```bash
python -m ai_mad demo
```

The demo first evaluates SDI predictions for steel on the test set. It then trains a second model using all 333 steel compositions from the literature. For each model, it trains one network per fold for 20 epochs using two folds. The demo evaluates 40 proposed compositions and saves the two selected candidates in `results/runs/design/steel/SDI/round-1/quick-seed42/example/candidates.csv` by default.

### Model evaluation

Each `evaluate` command trains the model or resumes training, then evaluates its predictions on the supplied test set. The optional `prepare` command creates the training and test tables without training a model.

```bash
python -m ai_mad prepare --system all --target SDI
python -m ai_mad evaluate --system all --target SDI
python -m ai_mad evaluate --system steel --target UTS
python -m ai_mad evaluate --system steel --target UE
python -m ai_mad evaluate --system nine_elements_without_steel --target UTS
python -m ai_mad evaluate --system nine_elements_without_steel --target UE
```

For SDI, `--system all` includes all four datasets. For UTS and UE, it includes the five-element steel dataset and the nine-element dataset excluding high-strength steels (Extended Data Figs. 4 and 5). We train a separate model for each property using individual tensile measurements. Each model uses the same element order, network architecture and grouping of compositions for training, testing and cross-validation as the corresponding SDI model.

Repeat five-fold cross-validation 20 times. In each fold, train six networks with different initial weights. Use Adam with an initial learning rate of 0.001 and train for up to 5,000 epochs. For each network, restore the weights from the epoch with the lowest validation mean squared error (MSE).

For each of the six networks, calculate the squared Pearson correlation between predicted and observed values in the validation set and round it to six decimal places. Keep the network with the highest value. This gives 100 networks in total. For each sample, use the mean of their predictions as the predicted value and the population standard deviation as the estimated uncertainty. See the [system configurations](../configs/) for batch sizes, layer widths and early stopping settings.

Compare `test_metrics.json` with the test results reported for the same alloy system and prediction target. The main error measures are MAE, MAPE (%), MSE and RMSE. The code also reports the squared Pearson correlation and the coefficient of determination. Training metrics use predictions from all networks on the training set.

### Steel design

```bash
python -m ai_mad design --round 1
python -m ai_mad design --round 2
python -m ai_mad design --round 3
python -m ai_mad customize --system steel
```

Each command starts from the full steel database and adds the experimental data available before the specified round. You can run each command independently. The same SDI coefficients are used throughout steel design.

| Command | Experimental alloys included in training | Training compositions | Output |
| --- | --- | ---: | --- |
| `design --round 1` | None | 333 | Search and predictions for alloys 1–2 |
| `design --round 2` | 1–2 | 335 | Search and prediction for alloy 3 |
| `design --round 3` | 1–3 | 336 | Search and predictions for alloys 4–5 |
| `customize --system steel` | 1–5 | 338 | All three target grids and shortlists |

The simulated annealing temperature starts at 100. Every 10 steps, the algorithm multiplies it by 0.812. The search ends when the temperature falls below 10⁻⁷, after 1,000 steps.

At each step, the algorithm draws a random change for each element from a uniform distribution within ±0.15 wt.% C, ±4 wt.% Mn, ±1.5 wt.% Al and ±1 wt.% Si. If an element content exceeds its allowed range, the algorithm sets it to the nearest limit. Fe makes up the balance.

The algorithm ranks all proposed compositions by predicted SDI, including those rejected during the search. It compares the element contents to six decimal places to identify duplicates. With the default experimental data, the model also predicts SDI for the alloys tested in the study for comparison.

To use your own experimental results with `design`, supply one `--feedback FILE.csv` for each earlier round, in chronological order. Each file must include the nominal contents of `C,Mn,Al,Si,Fe` in wt.% and the mean experimental `SDI` calculated with the steel design coefficients. For a composition already in the training set, supply the updated mean across all measurements.

Set `stage=design` on every row. You can use `protocol` in place of `stage`. If both columns are present, both must contain `design`. If you include a `round` column, its value must match the round number, starting at 1. The `customize` command uses the five experimental alloys in Supplementary Table 2.

```csv
C,Mn,Al,Si,Fe,SDI,stage,round
1,23,0,0,76,10.9618,design,1
1.6,24,0,0,74.4,11.6327,design,1
```

The [customized design search](methodology.md#customized-design) evaluates every composition in the three grids. It includes predictions exactly 0.03 above or below the target. Compositions with equal prediction uncertainty are sorted by C, then Mn, Al and Si. If fewer than 30 compositions qualify, the program reports the actual number, including zero, and keeps the same target range.

### Run directories and checkpoints

Add `--quick` to `evaluate`, `design` or `customize` to train only two networks for 20 epochs each. With `--quick`, `design` still evaluates 1,000 proposed compositions per round and `customize` still screens all three grids. Use `--seed` to change the default random seed of 42 and `--output` to choose the results directory.

| Location below the [results directory](#running-the-notebooks) | Contents |
| --- | --- |
| `evaluation/<system>/SDI/<budget>-seed<N>-full-reference/` | Train and test tables, `training_predictions.csv`, `test_predictions.csv`, `training_metrics.json` and `test_metrics.json`. The suffix indicates that all measurements in each selected reference group determine the SDI direction. |
| `evaluation/<system>/<target>/<budget>-seed<N>/` | The same tables and metrics for UTS and UE controls |
| `design/steel/SDI/round-<N>/<budget>-seed<N>/` | Full training table, SDI coefficients and fitted ensemble for the selected round |
| `search/` under rounds 1–3 | `search_history.csv`, `top10.csv`, `candidates.csv` |
| `paper_comparison.csv` under rounds 1–3 | For runs using Supplementary Table 2, this file compares the mean predicted SDI and standard deviation from this run with the values reported for each alloy tested in that round. `delta_vs_paper` is the new mean prediction minus the reported prediction. |
| `customized/` under round 4 | `summary.csv` lists each tested alloy’s rank in the new search and whether it is among the top 30. A blank rank means its predicted SDI is outside the target range. Each folder contains `matches.csv` and `top30.csv`. |

Each SDI run saves the coefficients in `calibration.json`. The `models/` folder stores network weights in NPZ files, validation row numbers, random seeds, validation scores, training settings and checksums. When you repeat a command, the code checks the saved inputs and weights and reuses the completed networks. To resume an interrupted CUDA training run, repeat the original `scripts/train_cuda.py` command. If you change the inputs, software versions or network architecture, choose a new directory with `--output`. Results can vary with hardware and software versions.

## Verification

```bash
python -m pytest -q
python -m ai_mad sources --system all
```

The optional `sources` command extracts tensile data from the steel workbook and from the medium- and high-entropy alloy workbooks. The tests check the training and test sets, SDI coefficients, reference group sizes, experimental SDI values, cross-validation folds, saved weights, simulated annealing and the three grid searches.
