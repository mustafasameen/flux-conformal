# flux-conformal

[![tests](https://github.com/mustafasameen/flux-conformal/actions/workflows/tests.yml/badge.svg)](https://github.com/mustafasameen/flux-conformal/actions/workflows/tests.yml)

Prediction intervals for daily gross primary production (GPP) and evapotranspiration (ET) at flux towers that no model has seen.

Averaged over these held-out towers, conformal calibration brings the intervals close to 90% coverage, yet single towers fall below 80% coverage far more often than in simulations of correctly calibrated intervals. At 210 towers of a second benchmark, CarbonFluxBench (CarbonBench below), 19.5% had GPP coverage below 80% under one conformal threshold shared by all towers, against 0.7% in those simulations, which model only the dependence of misses between consecutive days. A tower's widening is the amount by which both ends of its raw quantile-forest interval must move outward to reach 90% coverage. In the spatial split of FLUXtrapolation, the test towers are chosen at random. Among the calibration towers of that split, the GPP widening in a tower's earlier years ranked its widening in later years with a Spearman correlation of 0.78 (95% CI 0.67 to 0.87, 120 towers). In the same split, the mean widening of a tower's 10 nearest towers, in geography or in the model's meteorological and satellite predictors, had a larger mean absolute error than the median of all other towers. The errors were 0.50 and 0.49 against 0.47 µmol m⁻² s⁻¹ (daily means), and neither difference was statistically significant. In the TA40 split, which holds out the 40 warmest towers, the geographic neighbours did worse than the median, and that difference was statistically significant. The tower's own earlier years gave an error of 0.30, but that history exists only at towers that have already been measured.

The repository documents this failure structure and tests one remedy: weighting the towers used for calibration by their similarity to the target tower, in geography, in satellite embeddings or in the model's own predictors. In exploratory leave-one-tower-out tests on the 167 FLUXtrapolation calibration towers, only weighting by the model's predictors did better than giving the same weights to towers at random, for GPP in both splits. Its gain over widening every interval by the same amount was about 5% of the coverage deficit and was not statistically significant after correction for multiple comparisons. At the 210 CarbonBench towers, under a design fixed before any of their flux values were read, its estimated gain was 0.00 percentage points of coverage (90% interval -0.09 to +0.09). This interval rules out a gain as large as the one seen in those exploratory tests but not one half that size, so the second test was inconclusive.

This code builds conformal 90% intervals for daily GPP and ET at held-out eddy-covariance towers of the FLUXtrapolation benchmark. Whole towers are held out, and the conformal threshold gives each calibration tower the same weight, whatever its number of days. It uses 10-fold site-grouped cross-fitting so that every calibration score comes from a model that never saw that tower. The repository compares these interval methods:

- quantile regression forest (QRF) bands and LightGBM quantile bands;
- conformalized quantile regression (CQR) on either model;
- a site-equal conformal threshold, hierarchical conformal prediction (HCP; Lee, Barber and Willett, arXiv 2306.06342), which gives each calibration tower the same weight;
- a GeoConformal-style threshold that weights calibration towers by distance to the test tower;
- an arm that adds TESSERA satellite-embedding features.

Coverage is scored tower by tower on the benchmark's own test sites, for a spatial split and a warm-site (TA40) split. The code also tests whether weighting the calibration towers by their similarity to the test tower, in geography, in TESSERA embeddings or in the model's own predictors, identifies the towers where coverage fails.

![Method overview: whole towers are held out, each calibration tower is scored by a model fitted without it, and coverage is checked tower by tower](figures/fig0_method.png)

## Where the intervals fail

Coverage is the share of test days on which the observed flux falls inside a tower's 90% interval, and the coverage deficit is the mean shortfall of tower coverage below 0.90. Each FLUXtrapolation split has 40 test towers: the spatial split holds out randomly selected towers, and the TA40 split holds out the 40 warmest towers. The 167 calibration towers are scored by models fitted without them; the two splits share 133 of them, so agreement between the splits shows consistency within largely the same towers.

- Averaged over towers, CQR on the QRF raised coverage in every split and flux, to 0.89 to 0.92 from 0.88 to 0.90 for the raw QRF quantiles (`fig2_ecdf`, `fig3_arms`). The Gneiting-Raftery interval score, which penalises both width and misses, showed no detectable change.
- The average hides failures at single towers. In the spatial split, five towers in the Sacramento-San Joaquin Delta, a cluster identified after the evaluation, had a mean CQR coverage for GPP of 0.70 against 0.92 at the other towers. In the TA40 split, one Utah grassland had a CQR coverage for GPP of 0.14 (`fig1_map`).

  ![Map of the 40 held-out towers in each split, coloured by CQR coverage of daily GPP; the poorly covered towers cluster in a few places, including the Sacramento-San Joaquin Delta](figures/fig1_map.png)

- These failures are far larger than sampling noise. Across the four split and flux combinations, the coverage deficit of CQR on the QRF was 0.036 to 0.046, and 7.5% to 20% of the 40 test towers fell below 80% coverage. Simulations of correctly calibrated intervals, which keep each tower's number of days and the day-to-day dependence of its misses, gave deficits of 0.007 to 0.009 and at most 0.8% of towers below 80% (2,000 runs). At the 210 CarbonBench towers, with one threshold for all towers, the GPP deficit was 0.063 against 0.010 in the simulations. The simulations model only dependence between consecutive days, so the simulated values are a lower bound on the noise (`fig8_failure_structure`, panel a).
- In three of the four FLUXtrapolation cases, a few towers carried more of the deficit than in the simulations, although some concentration is expected by chance, because a tower above 90% adds nothing to the deficit. The worst 10% of towers carried 69% of the deficit for spatial GPP, 84% for TA40 GPP and 87% for TA40 ET, against 51% to 55% in the simulations. For spatial ET and at the CarbonBench towers the share was close to the simulated value (53% against 51%, and 58% against 57%). Grouping towers that lie within 50 km of one another, removing the six towers of the group with the largest deficit halved the spatial GPP deficit, from 0.046 to 0.022.
- The same towers fall short across years. Each calibration tower's record was split into its earlier and later calendar years, with the same seasons weighted equally in both halves and at least 100 days in each. For GPP in the spatial split, the widening of the QRF band that a tower needed in its earlier years ranked the widening it needed later with a Spearman correlation of 0.78 (95% CI 0.67 to 0.87, 120 towers). The correlation was 0.74 (0.62 to 0.84, 122 towers) in the TA40 split, and 0.63 and 0.67 for ET in the spatial and TA40 splits. Coverage itself correlated at 0.83 (0.76 to 0.88) between the two halves for spatial GPP (panel b). Towers in the worst quarter by earlier coverage had a later coverage deficit 0.12 (0.06 to 0.18) higher than the other towers (spatial GPP). The two splits share most of these towers, so their correlations are not independent, and the intervals resample single towers, treating nearby towers as independent.
- Neighbouring towers did not predict the later widening. For spatial GPP, the tower's own earlier years predicted it with a mean absolute error of 0.30 µmol m⁻² s⁻¹ (panel c). The mean over its 10 nearest towers, the only neighbourhood size tested, gave 0.50 in geography and 0.49 in the model's predictor space, and the median of all other towers gave 0.47. The tower's own history beat the median by 0.17 (95% CI 0.07 to 0.27). Neither neighbour set differed significantly from the median in the spatial split; in the TA40 split the geographic neighbours were worse than the median by 0.059 (95% CI 0.001 to 0.117). A tower's own history is a measure of the information its record holds and is not available at an unmeasured site. Because the QRF already uses these predictors, the result concerns the uncertainty the model leaves, not the information in the predictors themselves.

  ![Three panels: the share of towers below 80% coverage under correctly calibrated simulations and as observed, for four FLUXtrapolation cells and CarbonBench; earlier against later coverage for 120 calibration towers; and the error of four estimates of a tower's later widening](figures/fig8_failure_structure.png)

- On calibration towers that fall short, most misses lie on one side, usually above the interval. Of the 23 calibration towers below 80% coverage for spatial GPP, 18 had at least 75% of their misses on one side, and at 15 of those the observed flux exceeded the upper bound. For spatial ET, all 22 such towers missed mainly on one side, 16 of them above. The 40 test towers have too few failing towers to check the direction.
- The bias of the QRF median at a tower persists across years. A tower's relative bias is the mean of observation minus median, divided by the mean width of the QRF band. Its relative bias in the earlier years ranked its relative bias in later years with a Spearman correlation of 0.82 (95% CI 0.71 to 0.89) for spatial GPP. The other three combinations of split and flux gave 0.71 to 0.81. Among towers with at least 10 misses in each half, most misses fell on the same side in both halves at 57 of 71 towers for spatial GPP and 57 of 70 for TA40 GPP. For ET the counts were 61 of 69 towers in the spatial split and 66 of 72 in the TA40 split. These counts cover only towers that fail repeatedly, and they largely restate the bias result in terms of misses.
- The constant-width HCP interval adds one amount to both sides of an XGBoost mean forecast. At the 40 test towers, its coverage on each tower's quarter of days with the highest predicted flux was 0.07 to 0.16 lower than on the tower's other days. For the CQR interval the difference was not statistically significant; its 95% intervals all include zero, so they do not establish equal coverage either. Those days fall mostly in the growing season, and the analysis does not separate season from flux level.
- GPP and ET intervals tend to fall short at the same towers. Across the 167 calibration towers of the spatial split, a tower's GPP coverage and its ET coverage had a Spearman correlation of 0.44 (95% CI 0.31 to 0.57). The TA40 split, which shares most of these towers, gave 0.36 (0.22 to 0.49). Of the quarter of towers with the lowest GPP coverage in the spatial split, 43% (29% to 55%) were also in the lowest quarter for ET, against 25% if the two were unrelated. GPP and ET come from the same tower, days and quality control, so this association does not separate shared data quality from a model error common to carbon and water.
- The QRF median, used as the point forecast, reached a pooled R² at the 40 test towers of 0.60 in the spatial split and 0.48 in the TA40 split for GPP, and 0.72 and 0.55 for ET. For spatial GPP its RMSE was 2.50 µmol m⁻² s⁻¹ and its mean bias, prediction minus observation, was -0.53 µmol m⁻² s⁻¹.

## Weighting similar towers

Each weighting rule is compared with uniform widening, which adds one amount to every interval so that the mean width equals the rule's.

- Distance weighting raised GPP coverage in the Delta cluster to 0.78, against 0.75 from uniform widening alone. Over all 40 towers, it did not detectably reduce the coverage deficit at equal mean width in any split or flux (`fig4_delta`).

  ![GPP coverage at the five Delta towers under equal tower weights, uniform widening and distance weighting, with interval widths, and the change in coverage deficit over all 40 towers at equal mean width in each split and flux](figures/fig4_delta.png)

- As 16 principal-component covariates, the TESSERA embeddings did not detectably lower the per-tower root-mean-square error (RMSE) at held-out towers in any split or flux (`fig5_tessera`). Weighting by embedding similarity gave no detectable gain over a single shuffled copy of the embeddings for GPP in the spatial split, with weights close to uniform; this comparison is not plotted.
- Exploratory tests compared several weightings on the 167 calibration towers, which the two splits largely share (133 of 167). Each tower was left out in turn and its interval set from the other towers' scores (`fig6_permutation`). For GPP in both splits, weighting by similarity in the model's meteorological and satellite predictors lowered the deficit relative to uniform widening more than any of 1000 random reassignments of the same weights to towers. Because the splits share most calibration towers, the two results are not independent. The reassigned weights on average did worse than uniform widening. The gain of predictor-similarity weighting over uniform widening, about 5% of the deficit, was not significant after a Bonferroni correction for 12 comparisons (three weightings, two splits, two fluxes). Distance and embedding weighting did not beat the reassignments after the same correction. For ET, predictor similarity beat the reassignments only in the TA40 split (p = 0.003, below the corrected threshold of 0.05/12), without a detectable gain over uniform widening.

  ![Leave-one-tower-out contrasts of distance, TESSERA and predictor-similarity weighting against uniform widening, each shown against 1000 random reassignments of the same weights, for GPP and ET in both splits](figures/fig6_permutation.png)

- Most of the gain of predictor-similarity weighting, over the 20 most similar calibration towers, came from widening. For spatial GPP, the coverage deficit was 0.041 with one threshold for all towers, 0.028 under the weighting and 0.030 under uniform widening to the weighting's mean width. Reassigning the weighting's own thresholds among the towers with knowledge of their coverage lowered the deficit to 0.023. That reassignment uses the evaluation data, so it measures how much better targeting of the same thresholds could gain and cannot serve as a method.
- An independent test checked the predictor-similarity weighting for GPP at 210 CarbonBench towers outside FLUXtrapolation, each more than 5 km from every calibration tower and every FLUXtrapolation tower. The calibration towers were the 180 FLUXtrapolation towers with at least 30 usable days in CarbonBench, and the QRF was refitted on CarbonBench's 18 predictors and each tower's vegetation type. The weighting kept its rule, with the number of neighbours scaled from 20 to 22 for the larger calibration set. The design and its decision rule were fixed before any CarbonBench flux value was read. Against uniform widening of equal mean width, the estimated change in coverage deficit was 0.00 percentage points, with a 90% interval of -0.09 to +0.09 (`fig7_carbonbench`). The interval comes from a bootstrap that resamples 145 groups of towers lying within 50 km of each other. It rules out a gain as large as the exploratory gains for GPP (0.16 and 0.14 points in the spatial and TA40 splits) but not a gain half that size, so the test is inconclusive. For 90% of the new towers, the weighting changed interval width by between -4.2% and +2.8%; of the 210 towers, the coverage deficit was lower at 27, higher at 32 and unchanged at 151. Mean coverage at the new towers was 0.885 under both the weighting and uniform widening, and 10% of the towers had coverage below 0.70.

  ![CarbonBench test at 210 new towers: per-tower GPP coverage under predictor-similarity weighting against uniform widening of equal mean width, the per-tower change in interval width, and the change in coverage deficit in the two exploratory splits and at the new towers](figures/fig7_carbonbench.png)

## Data

- Flux data: the FLUXtrapolation data set on Harvard Dataverse, doi:10.7910/DVN/Q1MPVG, licensed CC BY 4.0. It holds 207 per-site CSV files. `scripts/download_data.py` fetches them and checks the MD5 of each file against `data_manifest/dataverse_manifest.tsv`.
- Benchmark code: github.com/anyafries/FLUXtrapolation, pinned at commit c1728fea2880. The repository carries no licence, so it is not included here. Clone it into `external/FLUXtrapolation`; stage 01 uses its daily aggregation and feature definitions.
- Satellite embeddings: TESSERA embeddings (Feng et al., arXiv 2506.20380; CC0), fetched by stage 04.
- Please cite Fries et al., arXiv 2605.19812, for the benchmark.
- Independent towers: CarbonFluxBench (Rozanov et al., arXiv 2603.09868, version 2), the Hugging Face dataset alexroz/CarbonFluxBench at revision a3a84f90410924b258b1273943c0ec0ce14a62a9 (MIT), read with the benchmark's loader at code commit 2e8fea5 (github.com/alexxxroz/CarbonFluxBench, MIT). Stage 05a checks the file hashes and reproduces the paper's counts of 474 sites, 1,170,682 site-days and 490,232 quality-controlled site-days.

## Install

Stages 01 to 05c, the figures and the tests run on CPU with Python 3.11.

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Stage 04, `analysis/figures/fig0_patch.py` and `analysis/figures/fig5_delta_scene.py` need `geotessera`, which requires Python 3.12 or newer. Use a second environment for them and set `PY_TESSERA` to its interpreter. The plotting helper `figkit` is included in `analysis/figures/_figkit/`. Figure 0 needs the TESSERA patch image: run `analysis/figures/fig0_patch.py` (stage-04 environment) before `make_fig0_visual.py`; `./scripts/run_pipeline.sh 05` does both.

## Reproduce

Run everything from the repository root.

```
python3 scripts/download_data.py
git clone https://github.com/anyafries/FLUXtrapolation external/FLUXtrapolation
git -C external/FLUXtrapolation checkout c1728fea2880
./scripts/run_pipeline.sh            # all stages in order
./scripts/run_pipeline.sh 03         # one stage
python -m pytest -q                  # unit tests
```

Stage names are 00 download, 01 prepare, 02 models, 03 coverage, 03b and 03c controls, 03d RLCP (randomly localized conformal prediction) and width-matched uniform widening, 04 TESSERA fetch, 04b embedding features, 04c models on embedding features, 04e compare, 04f width-matched diagnostic, 03e locality, 03f property, 03fb permutation null, 05a CarbonBench fetch and audit, 05b CarbonBench models, 05c CarbonBench test, 06a tower failures against a noise floor, 06b persistence across years, 06c GPP and ET failure at the same towers and persistence of the median's bias, 05 figures. The pipeline is CPU only. Stages 02, 04 and 05b are the slow ones. Each stage reads its paths from `FC_*` environment variables; `FC_ROOT` defaults to the current directory.

## Repository layout

```
src/fluxcp/        conformal methods, metrics, models, data handling
stages/            one script per pipeline stage, plus readers that print the tables
tests/             unit tests
configs/           model settings for stage 02
analysis/          figure scripts (with the figkit helper) and regional tables
figures/           figures as PDF and PNG
data_manifest/     file list and MD5 sums for the Dataverse download
scripts/           download_data.py and run_pipeline.sh
```

## Figures

- `fig0_method`: how the intervals are built and checked, drawn on real towers and series.
- `fig1_map`: held-out towers on a map, coloured by coverage of the CQR interval.
- `fig2_ecdf`: distribution of per-tower coverage in each cell, for the uncalibrated and calibrated arms.
- `fig3_arms`: site-weighted coverage with bootstrap intervals, and relative interval width, for each method.
- `fig4_delta`: coverage and width at the Sacramento-San Joaquin Delta towers, and the effect of distance weighting against a uniform widening of equal mean width.
- `fig5_tessera`: the TESSERA embedding around the Delta towers, Delta coverage with and without TESSERA features against a uniform widening of equal mean width, and the change in held-out RMSE and in coverage deficit at equal width in each cell.
- `fig6_permutation`: leave-one-tower-out test on the calibration towers. For distance, TESSERA and predictor-similarity weighting, the coverage deficit relative to uniform widening of equal mean width, against 1000 random reassignments of the same weights to towers.
- `fig7_carbonbench`: the independent test at 210 CarbonBench towers. Panel a plots per-tower GPP coverage under predictor-similarity weighting against uniform widening of equal mean width, and panel b the per-tower change in interval width. Panel c gives the change in coverage deficit relative to uniform widening, in percentage points, in the two exploratory splits on the 167 FLUXtrapolation calibration towers (95% intervals) and at the new towers (90% interval, the pre-specified test). Negative values mean a lower deficit, and the dotted line marks half the exploratory gain in the spatial split.
- `fig8_failure_structure`: where intervals fail. Panel a compares, for the four FLUXtrapolation split and flux combinations (CQR on the QRF) and the CarbonBench towers (one threshold for all towers), the share of towers below 80% coverage in simulations of correctly calibrated intervals with the observed share. Panel b plots earlier against later coverage for the 120 spatial GPP calibration towers with at least 100 days in each half of their record. Panel c gives the mean absolute error (µmol m⁻² s⁻¹, daily means) of four estimates of a tower's later widening, for GPP in the spatial (filled) and TA40 (open) splits. The estimates are the tower's own earlier years, its 10 nearest towers in geography, its 10 nearest towers in predictor space and the median of all other towers.

## Citation

See `CITATION.cff`.

## License

The code is released under the MIT License (see `LICENSE`). The FLUXtrapolation data is CC BY 4.0, TESSERA embeddings are CC0, and the benchmark code has its own terms.
