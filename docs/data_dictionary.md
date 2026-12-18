# Data dictionary

[Overview](../README.md) · [Methods](methodology.md) · [Run the analyses](reproducibility.md)

## Evaluation datasets

For each alloy system, approximately 80% of the distinct compositions are used for training and 20% for testing. All tensile measurements of the same composition are assigned to the same set, even when the processing conditions differ. Some tensile measurements appear in more than one dataset.

| System | Unit | Measurements (train / test) | Compositions (train / test) | Prediction targets |
| --- | --- | ---: | ---: | --- |
| [Steel](../configs/steel.yaml) | wt.% | 1,191 / 182 | 266 / 67 | SDI, UTS, UE |
| [Nine elements excluding high-strength steels](../configs/nine_elements_without_steel.yaml) | at.% | 868 / 111 | 320 / 80 | SDI, UTS, UE |
| [Nine elements including high-strength steels](../configs/nine_elements.yaml) | at.% | 2,059 / 293 | 586 / 147 | SDI |
| [Sixteen elements](../configs/sixteen_elements.yaml) | at.% | 2,296 / 333 | 669 / 168 | SDI |

| Location | Contents |
| --- | --- |
| [Source data](../data/raw/) | Literature data, references and the groups of tensile measurements used to determine the orientation of the SDI contours. |
| [Training and test data](../data/splits/) | Each row represents one tensile test. For a given alloy system, the assignment of each composition to the training or test set is the same for all prediction targets. |
| [Processed tables](../data/processed/) | SDI values for individual tensile tests and the mean SDI for each composition, listed separately for the training and test sets. These values use the coefficients for model evaluation. |
| [Custom steel measurements](../data/experimental/) | The first worksheet, `Tabelle1`, lists the three nominal compositions, predictions and tensile properties for Extended Data Fig. 9. |

## Columns and units

| Field | Meaning |
| --- | --- |
| Element symbols | Each configuration file specifies the element order and units. For the five-element steel system, the order is C, Mn, Al, Si and Fe, all in wt.%. During the search, Fe makes up the balance to 100 wt.%. |
| `UTS` | Ultimate tensile strength in MPa. |
| `UE` | Uniform elongation in percentage points, e.g. 74.4 for 74.4%. |
| `SDI` | Dimensionless strength–ductility index. The SDI training target is the arithmetic mean across measurements of a composition. |
| `predicted_sdi`, `predicted_uts`, `predicted_ue` | Mean prediction across the neural networks, in the same units as the measured property. |
| `std`, `uncertainty` | Population standard deviation of the predictions from all networks for a given composition. It has the same units as the predicted property and is used to estimate prediction uncertainty. |
| `Year` | Publication year, where available in the steel literature file. |

To reproduce the benchmark, use the training and test datasets provided in `data/splits/`. The optional [workbook extractor](../src/ai_mad/preprocessing.py) can be used to extract tensile measurements directly from the original Excel files.

## SDI coefficients

For model evaluation, calculate the standard deviations of UTS and UE from the training data. For steel design, use all 1,373 initial steel measurements. In both cases, use all UTS and UE pairs in the selected reference groups to estimate the common orientation of the ellipses. The steel design coefficients remain fixed throughout the three design rounds and the final search. [SDI calculation](methodology.md#sdi-calculation)

| Stage and system | Reference rows | a (MPa) | b (percentage points) |
| --- | ---: | ---: | ---: |
| Evaluation · steel | 205 | 184.946625 | 11.513069 |
| Evaluation · nine elements excluding high-strength steels | 210 | 177.509851 | 14.399127 |
| Evaluation · nine elements including high-strength steels | 415 | 189.092191 | 13.521180 |
| Evaluation · sixteen elements | 438 | 194.071141 | 13.455463 |
| Design · steel | 205 | 193.479246 | 12.044728 |

The [processed tables](../data/processed/) use the coefficients for model evaluation. The table above shows six decimal places. Each run saves the full coefficients in `calibration.json`. In this file, `n_measurements` is the number of measurements used to calculate the standard deviations. `reference_group_sizes` gives the number of UTS and UE pairs in each reference group.

## Reported results

- The [model metrics table](../results/reference/reported_metrics.csv) lists the errors reported in Extended Data Figs. 2–5. The `split` column identifies the training or test set. Mean absolute error (MAE) and root mean squared error (RMSE) have the same units as the predicted property. Mean squared error (MSE) has squared units. Mean absolute percentage error (MAPE) is expressed as a percentage.
- The [experimental alloy table](../results/reference/experimental_alloys.csv) lists the nominal composition (wt.%), design round, predicted SDI, standard deviation of the predictions and mean experimental SDI for each alloy in Supplementary Table 2. Fe makes up the balance.
- The [processing conditions table](../results/reference/processing_conditions.csv) lists the mean UTS, mean UE and SDI for each of the 88 processing conditions in Supplementary Tables 4–8. HR means hot rolling. CR followed by a number gives the percentage reduction in thickness during cold rolling. Each condition contributes equally to the mean SDI for that alloy. Recalculating SDI from UTS and UE rounded to two decimal places can give slightly different values.
