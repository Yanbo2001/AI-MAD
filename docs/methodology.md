# How AI-MAD selects alloys

[Overview](../README.md) · [Data dictionary](data_dictionary.md) · [Reproduction guide](reproducibility.md)

## From the paper to the code

| Manuscript figure | Scientific question | Data and implementation |
| --- | --- | --- |
| [1 · Composition-only screening](figures/fig1.png) | How does AI-MAD screen alloys using chemical composition alone? | [Literature data](../data/raw/) · [Composition inputs](../src/ai_mad/models.py) |
| [2 · SDI and design](figures/fig2.png) | How is the mean SDI for a composition calculated from repeated tensile tests? | [SDI](../src/ai_mad/sdi.py) · [Mean SDI by composition](../src/ai_mad/data.py) |
| [3 · Evaluation and optimization](figures/fig3.png) | How accurately does the model predict SDI for compositions in the test set? How do new experimental results guide the next round of alloy design? | [Reported errors](../results/reference/reported_metrics.csv) · [Training](../src/ai_mad/training.py) · [Search](../src/ai_mad/optimization.py) |
| [4 · Experimental validation](figures/fig4.png) | What properties can individual processing routes achieve? | [Five alloys](../results/reference/experimental_alloys.csv) · [88 conditions](../results/reference/processing_conditions.csv) |
| [5 · Strain hardening](figures/fig5.png) | How does the steel deform after processing? | [Tensile data](../results/reference/processing_conditions.csv) · [Experimental interpretation](#experimental-validation) |

[![Physics-based models, conventional machine learning and direct screening from composition](figures/fig1-preview.jpg)](figures/fig1.png)

*Figure 1. AI-MAD screens compositions without the input of any microstructural descriptors. Researchers then select a processing route and characterize the resulting microstructure.*

## SDI calculation

Each point in Fig. 2a–b represents one tensile test and shows ultimate tensile strength (UTS, MPa) and uniform elongation (UE, %). Supplementary Table 1 lists the results for four representative steels. We use the six groups of steel measurements in Supplementary Fig. 2 to estimate the common orientation of the ellipses in Fig. 2c.

Divide UTS and UE by their respective population standard deviations $s_U$ and $s_E$. For each group $g$, calculate the covariance matrix of the two normalized variables. The unit eigenvector $(u_g,v_g)$ corresponding to the smaller eigenvalue points along the minor axis of the ellipse. Here $u_g$ and $v_g$ are its horizontal and vertical components. Each group contributes equally to the coefficients $a$ and $b$ in equation (1).

$$
a = s_U\,\mathrm{mean}_g |v_g|,\qquad
b = s_E\,\mathrm{mean}_g |u_g|,\qquad
\mathrm{SDI} = \frac{\mathrm{UTS}}{a} + \frac{\mathrm{UE}}{b}
$$

Lines of constant SDI are parallel to the common direction of the major axes of the ellipses. The farther a line is from the origin, the higher its SDI. For each composition, the model predicts the mean SDI across all tensile tests for that composition.

**Model evaluation.** Assign each composition and all its tensile measurements to either the training set or the test set. Calculate the standard deviations of UTS and UE from the training set. The [SDI calculation](../src/ai_mad/sdi.py) uses all UTS and UE pairs on each selected worksheet of `Data for SDI calculation.xlsx` to estimate the orientation of that group’s ellipse. Use the same coefficients for the training and test sets. [Coefficients and units](data_dictionary.md#sdi-coefficients)

**Steel design.** Recalculate the SDI coefficients using all 1,373 tensile measurements in the initial steel database and the six reference groups. Calculate the mean SDI for each of the 333 steel compositions. Keep these coefficients fixed when calculating SDI for the experimental alloys and throughout all subsequent searches.

## How well does composition predict performance?

Each one-dimensional convolutional neural network (1D CNN) takes the element contents in the order specified in the [configuration file](../configs/). For the five-element steel model, multiply the carbon content by 10 before training and prediction. Repeating five-fold cross-validation 20 times gives 100 selected networks. The mean of their predictions is the model prediction. The population standard deviation of the predictions estimates the prediction uncertainty.

[![SDI prediction, carbon and manganese contours and the results of three rounds](figures/fig3-preview.jpg)](figures/fig3.png)

*Figure 3. Panels a and b compare predicted and experimental SDI for high-strength steels and for the nine-element dataset excluding high-strength steels, respectively. Panels c–e show how experimental feedback affects the search and the predictions. Panel f compares the five experimental alloys with compositions from the literature.*

Extended Data Fig. 1 describes the expanded database and Supplementary Table 10 lists representative measurements. Extended Data Figs. 2 and 3 report training and test SDI errors for all four datasets. The UTS and UE models in Extended Data Figs. 4 and 5 are trained separately. They use the same network architecture, training and test compositions, and cross-validation folds as the corresponding SDI model. Each tensile test contributes an individual measurement. All tests for the same composition stay in the same fold. [Evaluation code](../src/ai_mad/evaluation.py)

## Three design rounds

Simulated annealing (SA) starts from the composition with the highest predicted SDI among the training compositions within the search limits. The limits are 0–3 wt.% C, 0–40 wt.% Mn, 0–15 wt.% Al and 0–10 wt.% Si, with Fe as the balance.

Each round evaluates 1,000 proposed compositions. All proposals are ranked by predicted SDI, including those rejected during the search. The code compares element contents to six decimal places to remove duplicates. Of the ten highest-ranked distinct compositions, we select the one with the highest mean predicted SDI (exploitation) and the one with the greatest prediction uncertainty among the remaining nine (exploration).

For experimental validation, the researchers rounded C to the nearest 0.1 wt.% and Mn, Al and Si to the nearest 1 wt.%, with Fe as the balance. They used these nominal compositions to prepare the alloys and to update the training data after each round.

[Supplementary Table 2](../results/reference/experimental_alloys.csv) lists the nominal compositions and mean experimental SDI values. Round 2 adds the results for alloys 1 and 2. Round 3 also includes alloy 3. One of the two candidates from round 2 was dropped because of forming difficulties (Fig. 3e). After round 3, the results for alloys 4 and 5 are added to train the model for customized design. The [training data](../src/ai_mad/feedback.py) use nominal compositions. Supplementary Table 3 lists the measured compositions used for the phase calculations in Extended Data Fig. 6.

## Experimental validation

Alloy 4 had a mean experimental SDI of **11.8366** across 12 processing conditions. Cold rolling by 50% followed by annealing at 950 °C for five minutes gave a mean UTS of 1,238.65 MPa and a mean UE of 74.44%. The reported SDI for this condition was **12.5825**. Multiplying strength in GPa by elongation in percent gives **92.21 GPa·%**. [Supplementary Tables 4–8](../results/reference/processing_conditions.csv)

[![Tensile response, strain hardening, deformation twins and twin volume fraction](figures/fig5-preview.jpg)](figures/fig5.png)

*Figure 5. Panels a–b compare tensile response and strain hardening. Panels c–e show deformation at 4.9%, 18.2% and 33.7% true strain. Panel f compares twin volume fractions.*

Extended Data Figs. 7 and 8 show tensile curves and microstructure at 47% true strain for alloy 4. Supplementary Note 1 and Supplementary Fig. 1 describe the neutron diffraction analysis. Supplementary Table 9 provides thermodynamic parameters for stacking fault energy (SFE) calculation.

## Customized design

For the three steels in Extended Data Fig. 9, train the final model on all 338 compositions available after round 3. Evaluate all combinations of element contents within the limits below, including both endpoints. Vary C in steps of 0.05 wt.% and Mn, Al and Si in steps of 1 wt.% where they are allowed to vary. Fe makes up the balance.

| Design case | Target SDI | Mn | Al | Si | Grid points | Experimental selection (wt.%) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Medium-Mn | 8 | 3–15 | 0–15 | 0–10 | 139,568 | Fe–0.25C–6Mn–3Al |
| Lightweight | 8 | 15–40 | 9–15 | 0–10 | 122,122 | Fe–1C–25Mn–11Al |
| Ternary | 10 | 0–40 | 0 | 0 | 2,501 | Fe–1.3C–17Mn |

For all three steels, C ranges from 0 to 3 wt.%. For each steel, keep the compositions whose predicted SDI differs from the target by at most 0.03. Rank these compositions by the standard deviation of the predictions, from lowest to highest. In the study, the researchers selected one of the top 30 compositions for each steel and tested it experimentally. Retraining the model can change the rankings. [Grid search](../src/ai_mad/targeted_design.py) · [Experimental measurements](../data/experimental/)
