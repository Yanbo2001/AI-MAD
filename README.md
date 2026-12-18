# AI-MAD

**Microstructure-agnostic artificial intelligence discovers strong and ductile steels**

[Walkthrough](notebooks/01_AI_MAD_walkthrough.ipynb) · [Quick start](#quick-start) · [Design workflow](#design-workflow) · [Model performance](#model-performance-and-iterative-discovery) · [Datasets](#datasets) · [简体中文](README.zh-CN.md)

## Can we screen steels for strength and ductility using chemical composition alone?

Two specimens of the same steel can have very different tensile properties after heat treatment. That makes it hard to rank compositions when the literature reports processing histories unevenly. AI-MAD uses **chemical composition alone** to estimate a steel’s average **strength–ductility index (SDI)** across the processing conditions measured.

Three rounds of design and testing led to a steel that reached **1.24 GPa tensile strength at 74.4% uniform elongation** after post-processing.

### From chemical composition to strength–ductility potential

[![Tensile measurements for each composition define a common trade-off direction. A prediction and search loop guides new experiments.](docs/figures/fig2-preview.jpg)](docs/figures/fig2.png)

**How to read the diagram.** Panels **a–c** show the relationship between ultimate tensile strength (UTS) and uniform elongation (UE). We calculate SDI for each tensile test and average the values for each composition. Panels **d–h** show how we use these data to train the model, search for candidate alloys and test them experimentally. We add the experimental results to the database before retraining the model for the next round.

## Quick start

In a fresh **Python 3.11** environment, install the project from the cloned repository root.

```bash
python -m pip install -e ".[notebook]"
```

Run `python -m ai_mad demo` for the command-line demo or `python -m jupyter lab` to open either notebook.

- [Study walkthrough](notebooks/01_AI_MAD_walkthrough.ipynb) compares prediction errors for eight models with the values reported in the manuscript. It covers three rounds of alloy design, screens 264,191 grid points and recalculates SDI and the strength–ductility product for [88 processing conditions](results/reference/processing_conditions.csv) in Supplementary Tables 4–8.
- [Steel example](notebooks/02_quick_example.ipynb) evaluates 67 held-out steel compositions and follows the first 1,000 annealing proposals through selection of two candidates.

Both notebooks use 100 networks per ensemble and share matching checkpoints under `results/runs/notebooks/walkthrough/`. The [reproduction guide](docs/reproducibility.md#running-the-notebooks) describes training and the saved outputs.

## Design workflow

| Stage | What the model learns or selects | Code |
| --- | --- | --- |
| Model evaluation | Split by composition. Use training measurements for the UTS and UE standard deviations and complete reference groups for the SDI direction. | [Data](src/ai_mad/data.py) · [SDI](src/ai_mad/sdi.py) · [Evaluation](src/ai_mad/evaluation.py) |
| Single-property predictions | For the five-element steels and the nine-element dataset excluding high-strength steels, train separate models for UTS and UE. Use the same network architecture as for SDI and retain each tensile test as a separate data point. | [Architecture](src/ai_mad/models.py) · [Cross-validation by composition](src/ai_mad/training.py) |
| Steel design | Calculate the SDI coefficients using all 1,373 steel measurements and the six reference groups. Start with the mean SDI for each of 333 compositions. Evaluate 1,000 candidate compositions per round. | [Simulated annealing](src/ai_mad/optimization.py) |
| Experimental feedback | After each round, add the composition and mean experimental SDI of each alloy tested. The training set grows from 333 to 335, then 336 and finally 338 compositions. | [Feedback](src/ai_mad/feedback.py) |
| Customized design | Screen three composition grids with the final model. Within ±0.03 of the target SDI, retain up to 30 candidates with the lowest prediction spread. | [Grid search](src/ai_mad/targeted_design.py) |

**Full runs.** The commands below evaluate SDI predictions, run the first round of steel design and screen steels for a target SDI. See the [reproduction guide](docs/reproducibility.md) for all commands and output files.

```bash
python -m ai_mad evaluate --system all --target SDI
python -m ai_mad design --round 1
python -m ai_mad customize --system steel
```

## Model performance and iterative discovery

**Reported results** · SDI prediction errors on held-out compositions, from Extended Data Fig. 3. The five-element and nine-element test sets below contain 67 and 80 compositions, respectively.

| Alloy system | MAE | MAPE | MSE | RMSE |
| --- | ---: | ---: | ---: | ---: |
| Fe–C–Mn–Al–Si steels | 0.7445 | 11.23% | 0.8235 | 0.9075 |
| Nine elements excluding high-strength steels | 0.7048 | 10.38% | 0.8951 | 0.9461 |

[![Predicted and measured SDI, changes in the composition search and results from three rounds of experiments.](docs/figures/fig3-preview.jpg)](docs/figures/fig3.png)

- **Prediction accuracy (a–b).** Blue points represent the training set and red points represent the test set. The closer a point is to the diagonal, the smaller the prediction error.
- **Learning from experiments (c–d).** Panel c compares the predicted SDI contours for rounds 1 and 3 after experimental results were added to the training data. Panel d compares prediction accuracy in these two rounds. The inset focuses on compositions with high SDI.
- **Choosing alloys (e–f).** From the ten compositions with the highest predicted SDI, we select the one with the highest mean prediction (exploitation) and the one with the greatest prediction uncertainty among the remaining nine (exploration). Panel e compares the maximum SDI measured for each of the five alloys with the literature maximum. Panel f shows where these alloys lie among the compositions reported in the literature.

Run the [evaluation commands](docs/reproducibility.md#model-evaluation) and compare the prediction errors with the [reported values](results/reference/reported_metrics.csv) for the same alloy system, prediction target and dataset (training or test). See [SDI calculation](docs/methodology.md#sdi-calculation) for details.

## Experimental validation

### Discovery of an ultra-high-carbon austenitic steel

In round 3 of the study, the model predicted an SDI of **10.3926 ± 0.4215** for alloy 4 (mean ± standard deviation across 100 networks). The mean experimental SDI across 12 processing conditions was **11.8366**. The table shows the tensile properties obtained under one of these conditions.

| Nominal composition (wt.%) | Tensile strength | Uniform elongation | Strength–ductility product |
| --- | ---: | ---: | ---: |
| Fe–1.2C–23Mn | **1.24 GPa** | **74.4%** | **92 GPa·%** |

[![Strength and uniform elongation of alloy 4 after different processing routes, compared with steels from the literature.](docs/figures/fig4-preview.jpg)](docs/figures/fig4.png)

**Reading the experimental results.** Panel **a** shows how the SDI of steels reported in the literature changed over time. Panel **b** shows SDI values across the design rounds. In **c**, circles represent literature data and stars represent alloy 4 under different processing conditions. Panel **d** compares the chemical compositions of the steels in the database with those of the five experimental alloys.

The peak SDI of **12.58** and the strength–ductility product of **92 GPa·%** both occurred after 50% cold rolling and annealing at 950 °C for five minutes. The product is tensile strength in GPa multiplied by uniform elongation in percentage points. [Five tested alloys](results/reference/experimental_alloys.csv) · [88 processing conditions](results/reference/processing_conditions.csv)

### Designing for a target SDI

The target SDI was 8 for medium-Mn and high-Mn lightweight steels and 10 for Fe–C–Mn ternary steel. In the study, the researchers selected one composition from each of three shortlists for experimental testing. The notebook evaluates 264,191 grid points across the three searches. The resulting shortlists may differ from those in the study. [Grid limits and selection criteria](docs/methodology.md#customized-design) · [Experimental data](data/experimental/)

## Datasets

The table lists the number of **distinct compositions** in the training and test sets for each alloy system. Each configuration file specifies the order of the elements, the units of composition, the network architecture and the training settings.

| Alloy system | Train | Test | Configuration |
| --- | ---: | ---: | --- |
| [Fe–C–Mn–Al–Si steels](data/processed/steel/) | 266 | 67 | [5 elements](configs/steel.yaml) |
| [Excluding high-strength steels](data/processed/nine_elements_without_steel/) | 320 | 80 | [9 elements](configs/nine_elements_without_steel.yaml) |
| [Including high-strength steels](data/processed/nine_elements/) | 586 | 147 | [9 elements](configs/nine_elements.yaml) |
| [Expanded alloy database](data/processed/sixteen_elements/) | 669 | 168 | [16 elements](configs/sixteen_elements.yaml) |

[Source workbooks](data/raw/) · [Measurement splits](data/splits/) · [Data dictionary](docs/data_dictionary.md) · [Reproduction guide](docs/reproducibility.md)

## Contributors

**Binhan Sun** collected the raw data.

**Ning Wang** developed the mathematical implementation of the SDI calculation.

**Yanbo Wang** ([@Yanbo2001](https://github.com/Yanbo2001)) preprocessed the data, implemented machine learning and optimization code, fabricated the alloys, performed mechanical tests and analyzed the data.

**Bo Peng** ([@Bop2000](https://github.com/Bop2000)) implemented machine learning and optimization code.

**Manuscript** · Yanbo Wang et al., *Microstructure-agnostic artificial intelligence discovers strong and ductile steels*. Unpublished manuscript.
