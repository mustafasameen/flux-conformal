# Conformal prediction intervals for upscaled carbon and water fluxes hold on average but fail at individual towers

**flux-conformal** · Mustafa Sameen, University of Florida

[![tests](https://github.com/mustafasameen/flux-conformal/actions/workflows/tests.yml/badge.svg)](https://github.com/mustafasameen/flux-conformal/actions/workflows/tests.yml)

Prediction intervals can cover 90% of observations on average and still cover far fewer at some individual sites. This project measures that gap for conformal prediction, using daily carbon and water fluxes at measurement towers held out of training. On the two main test splits, average coverage is 89% to 92%, but 7.5% to 20% of the towers fall below 80%.

Machine-learning upscaling extends eddy-covariance estimates of gross primary production (GPP) and evapotranspiration (ET) to places without towers. A tower's coverage is the share of its days on which the observed flux falls inside that day's prediction interval, here a nominal 90% interval. Average coverage over towers held out of training can hide individual towers where coverage falls well below 90%. This repository builds conformal intervals around a quantile regression forest (QRF) and checks their coverage tower by tower at towers that the FLUXtrapolation benchmark holds out of training. It then tests one remedy, weighting the calibration towers by their similarity to each test tower in the model's predictors, at 210 towers of a second benchmark, CarbonFluxBench (CarbonBench below). It uses two of FLUXtrapolation's site splits, each holding out 40 test towers: the spatial split holds out randomly chosen towers, and the TA40 split, named for air temperature (TA), holds out the 40 warmest.

## Main findings

1. **Coverage is close to 90% on average but fails at single towers.** Conformalized quantile regression (CQR) brought mean coverage at the 40 held-out towers of each FLUXtrapolation split to between 0.89 and 0.92. Yet 7.5% to 20% of these towers had coverage below 80%, against at most 0.8% in simulations of correctly calibrated intervals that keep each tower's number of days and the day-to-day dependence of its misses (Table 1). At the CarbonBench towers the shares were 19.5% and 0.7%.
2. **The same towers fall short across years.** A tower's widening is the amount by which both ends of its raw QRF band, the forest's 5% to 95% quantiles, must move outward to reach 90% coverage. The calibration towers of the spatial split are the 167 towers outside its test set. Of these, 120 have at least 100 days in each half of their record. At these towers, the GPP widening in a tower's earlier years ranked its widening in later years with a Spearman correlation of 0.78; its 95% confidence interval (CI) ran from 0.67 to 0.87.
3. **GPP and ET intervals tend to fall short at the same towers.** Across the 167 calibration towers of the spatial split, a tower's GPP coverage and its ET coverage had a Spearman correlation of 0.44 (95% CI 0.31 to 0.57).
4. **For GPP, a tower's 10 nearest towers did not predict its later widening better than the median of all towers.** In the spatial split, the median of all other towers predicted it with a mean absolute error of 0.47 µmol m⁻² s⁻¹ (daily means). The mean of the 10 nearest towers gave 0.50 in geography and 0.49 in the model's meteorological and satellite predictors. Neither difference was statistically significant. In the TA40 split the geographic neighbours were worse than the median by 0.059 µmol m⁻² s⁻¹ (95% CI 0.001 to 0.117), an interval that treats nearby towers as independent and is not corrected for the four neighbour comparisons. The tower's own earlier years gave 0.30, but that history exists only at towers that have already been measured.
5. **Weighting calibration towers by similarity gave no gain that survived correction for multiple comparisons, and the independent test was inconclusive.** In exploratory leave-one-tower-out tests on the 167 calibration towers, only weighting by similarity in the model's predictors did better than giving the same weights to towers at random, for GPP in both splits and for ET in the TA40 split. For GPP, its gain over uniform widening, which adds the same amount to every interval, was about 5% of the coverage deficit, the mean shortfall of tower coverage below 0.90. That gain was not statistically significant after correction for multiple comparisons. At the CarbonBench towers, under a design fixed before any of their flux values were read, the estimated change in the coverage deficit was 0.00 percentage points (90% interval -0.09 to +0.09). This interval rules out a gain as large as in the exploratory tests but not one half that size, so the test was inconclusive.

## How the intervals are built and checked

Whole towers are held out. The code builds conformal 90% intervals for daily GPP and ET at the held-out eddy-covariance towers of both FLUXtrapolation splits. Through 10-fold site-grouped cross-fitting, every calibration score comes from a model that never saw that tower. The conformal thresholds give every calibration tower the same total weight, whatever its number of days, as hierarchical conformal prediction (HCP; Lee, Barber and Willett, arXiv 2306.06342) does. Distance-weighted CQR and the similarity weighting tested below change only these tower weights. The repository compares these intervals:

- a climatology band for each vegetation type and month, without a model;
- raw 5% to 95% quantile bands of a QRF and of LightGBM;
- CQR on either model, with the threshold computed from the cross-fitted scores of all 167 calibration towers;
- a conformal residual interval, which adds one threshold to both sides of an XGBoost mean forecast;
- split CQR, the HCP procedure as published, which calibrates each of the 10 model fits only on the 16 or 17 towers it left out (labelled "Split CQR (HCP)" in the figures);
- distance-weighted CQR, which weights calibration towers by their distance to the test tower, a tower-level form of the distance weighting in GeoConformal prediction (Lou, Luo and Meng, arXiv 2412.08661);
- an arm that adds TESSERA satellite-embedding features.

Coverage is scored tower by tower on the benchmark's own test towers. The code also tests whether weighting the calibration towers by their similarity to the test tower, in geography, in TESSERA embeddings or in the model's own predictors, identifies the towers where coverage fails.

![Method overview: whole towers are held out, each calibration tower is scored by a model fitted without it, and coverage is checked tower by tower](figures/fig0_method.png)

*`fig0_method`: how the intervals are built and checked, drawn with the data of actual towers.*

## Where the intervals fail

The 167 calibration towers are scored by models fitted without them. The two splits share 133 of them, so agreement between the splits shows consistency within largely the same towers. Table 1 compares the observed failures with simulations of correctly calibrated intervals, which keep each tower's number of days and the dependence of its misses between consecutive days (2,000 runs).

**Table 1.** Coverage of CQR on the QRF at the held-out towers, with one conformal threshold for all test towers. For CarbonBench the QRF was refitted on CarbonBench predictors and the threshold set from 180 FLUXtrapolation calibration towers. Values in parentheses come from the simulations of correctly calibrated intervals.

| Test towers | Flux | Mean coverage | Coverage deficit | Towers below 80% coverage |
|---|---|---:|---:|---:|
| FLUXtrapolation, spatial split (40) | GPP | 0.89 | 0.046 (0.009) | 15.0% (0.8%) |
| FLUXtrapolation, spatial split (40) | ET | 0.90 | 0.040 (0.008) | 20.0% (0.2%) |
| FLUXtrapolation, TA40 split (40) | GPP | 0.91 | 0.042 (0.009) | 10.0% (0.5%) |
| FLUXtrapolation, TA40 split (40) | ET | 0.92 | 0.036 (0.007) | 7.5% (0.1%) |
| CarbonBench (210) | GPP | 0.87 | 0.063 (0.009) | 19.5% (0.7%) |

- Averaged over towers, CQR on the QRF raised coverage in every split and flux, to 0.89 to 0.92 from 0.88 to 0.90 for the raw QRF quantiles. The Gneiting-Raftery interval score, which penalises both width and misses, showed no detectable change.

  ![Site-weighted coverage with bootstrap intervals and relative interval width for six interval methods, in each split and flux](figures/fig3_arms.png)

  *`fig3_arms`: site-weighted coverage with 95% bootstrap intervals (a to d) and relative width (e to h) of each method in each split and flux. A tower's relative width is its mean interval width divided by its mean absolute flux, averaged here over towers. The shaded row is CQR on the QRF.*

- The average hides failures at single towers (`fig2_ecdf`). In the spatial split, five towers in the Sacramento-San Joaquin Delta, a cluster identified after the evaluation, had a mean CQR coverage for GPP of 0.70 against 0.92 at the other towers. In the TA40 split, one Utah grassland had a CQR coverage for GPP of 0.14 (`fig1_map`).

  ![Cumulative distribution of per-tower coverage for five interval methods in each split and flux](figures/fig2_ecdf.png)

  *`fig2_ecdf`: distribution of per-tower coverage in each split and flux, for five interval methods. The vertical line marks the nominal 0.90.*

  ![Map of the 40 held-out towers in each split, coloured by CQR coverage of daily GPP; the poorly covered towers cluster in a few places, including the Sacramento-San Joaquin Delta](figures/fig1_map.png)

  *`fig1_map`: the held-out towers of both splits, coloured by the CQR coverage of daily GPP.*

- These failures are far larger than sampling noise (Table 1). Across the four FLUXtrapolation cases, the coverage deficit was 0.036 to 0.046 and 7.5% to 20% of the test towers fell below 80% coverage, against simulated deficits of 0.007 to 0.009 and at most 0.8% of towers. At the CarbonBench towers the GPP deficit was 0.063 against 0.009 in the simulations. The simulations model only dependence between consecutive days, so the simulated values are a lower bound on the noise (`fig8_failure_structure`, panel a).
- In three of the four FLUXtrapolation cases, a few towers carried more of the deficit than in the simulations, although some concentration is expected by chance, because a tower above 90% adds nothing to the deficit. The worst 10% of towers carried 69% of the deficit for spatial GPP, 84% for TA40 GPP and 87% for TA40 ET, against 51% to 55% in the simulations. For spatial ET and at the CarbonBench towers the share was 53% and 58%, against 51% and 57% in the simulations. Grouping towers that lie within 50 km of one another, removing the six towers of the group with the largest deficit halved the spatial GPP deficit, from 0.046 to 0.022.
- The same towers fall short across years. Each calibration tower's record was split into its earlier and later calendar years, with the same seasons weighted equally in both halves and at least 100 days in each. For GPP in the spatial split, the widening of the QRF band that a tower needed in its earlier years ranked the widening it needed later with a Spearman correlation of 0.78 (95% CI 0.67 to 0.87, 120 towers). The correlation was 0.74 (0.62 to 0.84, 122 towers) in the TA40 split, and 0.63 and 0.67 for ET in the spatial and TA40 splits. Coverage itself correlated at 0.83 (0.76 to 0.88) between the two halves for spatial GPP (panel b). Towers in the worst quarter by earlier coverage had a later coverage deficit 0.12 (0.06 to 0.18) higher than the other towers (spatial GPP).
- Neighbouring towers did not predict the later widening better than the median of all towers. For spatial GPP, the tower's own earlier years predicted it with a mean absolute error of 0.30 µmol m⁻² s⁻¹ (panel c). The mean over its 10 nearest towers, the only neighbourhood size tested, gave 0.50 in geography and 0.49 in the model's predictor space, and the median of all other towers gave 0.47. The tower's own history beat the median by 0.17 (95% CI 0.07 to 0.27). Neither neighbour set differed significantly from the median in the spatial split. In the TA40 split the geographic neighbours were worse than the median by 0.059 (95% CI 0.001 to 0.117) and the predictor-space neighbours by 0.045 (95% CI -0.004 to 0.090). These intervals are not corrected for the four neighbour comparisons. A tower's own history is a measure of the information its record holds and is not available at an unmeasured site. Because the QRF already uses these predictors, the result concerns the uncertainty the model leaves, not the information in the predictors themselves.

  ![Three panels: the share of towers below 80% coverage under correctly calibrated simulations and as observed, for four FLUXtrapolation cells and CarbonBench; earlier against later coverage for 120 calibration towers; and the error of four estimates of a tower's later widening](figures/fig8_failure_structure.png)

  *`fig8_failure_structure`: where intervals fail. Panel a compares, for the four FLUXtrapolation split and flux combinations (CQR on the QRF) and the CarbonBench towers (one threshold for all towers), the share of towers below 80% coverage in simulations of correctly calibrated intervals with the observed share. Panel b plots earlier against later coverage for the 120 spatial GPP calibration towers with at least 100 days in each half of their record. Panel c gives the mean absolute error (µmol m⁻² s⁻¹, daily means) of four estimates of a tower's later widening, for GPP in the spatial (filled) and TA40 (open) splits. The estimates are the tower's own earlier years, its 10 nearest towers in geography, its 10 nearest towers in predictor space and the median of all other towers.*

- On calibration towers that fall short, most misses lie on one side, usually above the interval. Of the 23 calibration towers below 80% coverage for spatial GPP, 18 had at least 75% of their misses on one side, and at 15 of those the observed flux exceeded the upper bound. For spatial ET, all 22 such towers missed mainly on one side, 16 of them above. The 40 test towers have too few failing towers to check the direction.
- The bias of the QRF median at a tower persists across years. A tower's relative bias is the mean of observation minus median, divided by the mean width of the QRF band. Its relative bias in the earlier years ranked its relative bias in later years with a Spearman correlation of 0.82 (95% CI 0.71 to 0.89) for spatial GPP. The other three combinations of split and flux gave 0.71 to 0.81. Among towers with at least 10 misses in each half, most misses fell on the same side in both halves at 57 of 71 towers for spatial GPP and 57 of 70 for TA40 GPP. For ET the counts were 61 of 69 towers in the spatial split and 66 of 72 in the TA40 split. These counts cover only towers that fail repeatedly, and they largely restate the bias result in terms of misses.
- The conformal residual interval has the same width on every day. At the 40 test towers, its coverage on each tower's quarter of days with the highest predicted flux was 0.07 to 0.16 lower than on the tower's other days. For the CQR interval the difference was not statistically significant; its 95% intervals all include zero, so they do not establish equal coverage either. Those days fall mostly in the growing season, and the analysis does not separate season from flux level.
- GPP and ET intervals tend to fall short at the same towers. Across the 167 calibration towers of the spatial split, a tower's GPP coverage and its ET coverage had a Spearman correlation of 0.44 (95% CI 0.31 to 0.57). The TA40 split, which shares most of these towers, gave 0.36 (0.22 to 0.49). Of the quarter of towers with the lowest GPP coverage in the spatial split, 43% (29% to 55%) were also in the lowest quarter for ET, against 25% if the two were unrelated. GPP and ET come from the same tower, days and quality control, so this association does not separate shared data quality from a model error common to carbon and water.
- The QRF median, used as the point forecast, reached a pooled R² at the 40 test towers of 0.60 in the spatial split and 0.48 in the TA40 split for GPP, and 0.72 and 0.55 for ET. For spatial GPP its root-mean-square error (RMSE) was 2.50 µmol m⁻² s⁻¹ and its mean bias, prediction minus observation, was -0.53 µmol m⁻² s⁻¹.

## Weighting similar towers

Each weighting rule is compared with uniform widening, which adds one amount to every interval so that the mean width equals the rule's.

- Distance weighting raised GPP coverage in the Delta cluster to 0.78, against 0.75 from uniform widening alone. Over all 40 towers, it did not detectably reduce the coverage deficit at equal mean width in any split or flux (`fig4_delta`).

  ![GPP coverage at the five Delta towers under equal tower weights, uniform widening and distance weighting, with interval widths, and the change in coverage deficit over all 40 towers at equal mean width in each split and flux](figures/fig4_delta.png)

  *`fig4_delta`: coverage and width at the Sacramento-San Joaquin Delta towers, and the effect of distance weighting against a uniform widening of equal mean width.*

- As 16 principal-component covariates, the TESSERA embeddings did not detectably lower the per-tower RMSE at held-out towers in any split or flux (`fig5_tessera`). Weighting by embedding similarity gave no detectable gain over a single shuffled copy of the embeddings for GPP in the spatial split, with weights close to uniform; this comparison is not plotted.

  ![The TESSERA embedding around the Delta towers, Delta coverage with and without TESSERA features, and the change in held-out RMSE and in coverage deficit in each split and flux](figures/fig5_tessera.png)

  *`fig5_tessera`: the TESSERA embedding around the Delta towers, Delta coverage with and without TESSERA features against a uniform widening of equal mean width, and the change in held-out RMSE and in coverage deficit at equal width in each split and flux.*

- Exploratory tests compared several weightings on the 167 calibration towers, which the two splits largely share (133 of 167). Each tower was left out in turn and its interval set from the other towers' scores (`fig6_permutation`). For GPP in both splits, weighting by similarity in the model's meteorological and satellite predictors lowered the deficit relative to uniform widening more than any of 1000 random reassignments of the same weights to towers. Because the splits share most calibration towers, the two results are not independent. The reassigned weights on average did worse than uniform widening. The gain of predictor-similarity weighting over uniform widening, about 5% of the deficit, was not significant after a Bonferroni correction for 12 comparisons (three weightings, two splits, two fluxes). Distance and embedding weighting did not beat the reassignments after the same correction. For ET, predictor similarity beat the reassignments only in the TA40 split (p = 0.003, below the corrected threshold of 0.05/12), without a detectable gain over uniform widening.

  ![Leave-one-tower-out contrasts of distance, TESSERA and predictor-similarity weighting against uniform widening, each shown against 1000 random reassignments of the same weights, for GPP and ET in both splits](figures/fig6_permutation.png)

  *`fig6_permutation`: leave-one-tower-out test on the calibration towers. For distance, TESSERA and predictor-similarity weighting, the coverage deficit relative to uniform widening of equal mean width, against 1000 random reassignments of the same weights to towers.*

- Most of the gain of predictor-similarity weighting, over the 20 most similar calibration towers, came from widening. For spatial GPP, the coverage deficit was 0.041 with one threshold for all towers, 0.028 under the weighting and 0.030 under uniform widening to the weighting's mean width. Reassigning the weighting's own thresholds among the towers with knowledge of their coverage lowered the deficit to 0.023. That reassignment uses the evaluation data, so it measures how much better targeting of the same thresholds could gain and cannot serve as a method.
- An independent test checked the predictor-similarity weighting for GPP at 210 CarbonBench towers outside FLUXtrapolation, each more than 5 km from every calibration tower and every FLUXtrapolation tower. The calibration towers were the 180 FLUXtrapolation towers with at least 30 usable days in CarbonBench, and the QRF was refitted on CarbonBench's 18 predictors and each tower's vegetation type. The weighting kept its rule, with the number of neighbours scaled from 20 to 22 for the larger calibration set. The design and its decision rule were fixed before any CarbonBench flux value was read.
- Against uniform widening of equal mean width, the estimated change in coverage deficit at the CarbonBench towers was 0.00 percentage points, with a 90% interval of -0.09 to +0.09 (`fig7_carbonbench`). The interval comes from a bootstrap that resamples 145 groups of towers lying within 50 km of each other. It rules out a gain as large as the exploratory gains for GPP (0.16 and 0.14 points in the spatial and TA40 splits) but not a gain half that size, so the test is inconclusive. For 90% of the new towers, the weighting changed interval width by between -4.2% and +2.8%; of the 210 towers, the coverage deficit was lower at 27, higher at 32 and unchanged at 151. Mean coverage at the new towers was 0.885 under both the weighting and uniform widening, against 0.87 for CQR with one threshold (Table 1), and 10% of the towers had coverage below 0.70.

  ![CarbonBench test at 210 new towers: per-tower GPP coverage under predictor-similarity weighting against uniform widening of equal mean width, the per-tower change in interval width, and the change in coverage deficit in the two exploratory splits and at the new towers](figures/fig7_carbonbench.png)

  *`fig7_carbonbench`: the independent test at 210 CarbonBench towers. Panel a plots per-tower GPP coverage under predictor-similarity weighting against uniform widening of equal mean width, and panel b the per-tower change in interval width. Panel c gives the change in coverage deficit relative to uniform widening, in percentage points, in the two exploratory splits on the 167 FLUXtrapolation calibration towers (95% intervals) and at the new towers (90% interval, the pre-specified test). Negative values mean a lower deficit, and the dotted line marks half the exploratory gain in the spatial split.*

## Limitations

- The analyses of persistence, of neighbour prediction and of GPP and ET failing together use the calibration towers, which the two splits largely share, so the two splits do not give independent evidence. Their bootstrap intervals resample single towers and treat nearby towers as independent, so they are likely too narrow.
- The noise simulations model only the dependence of misses between consecutive days, so they are a lower bound on the noise.
- The Delta cluster was identified after the evaluation.
- The associations do not identify a cause. GPP and ET share each tower's data and quality control, and the days of highest predicted flux fall mostly in the growing season.
- The neighbour comparison covered GPP only and one neighbourhood size, 10 towers.
- The independent CarbonBench test covered one weighting rule for GPP only, and it was inconclusive.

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

The stages are:

- 00 download
- 01 prepare
- 02 models
- 03 coverage
- 03b and 03c controls
- 03d RLCP (randomly localized conformal prediction) and width-matched uniform widening
- 04 TESSERA fetch
- 04b embedding features
- 04c models on embedding features
- 04e compare
- 04f width-matched diagnostic
- 03e locality
- 03f property
- 03fb permutation null
- 05a CarbonBench fetch and audit
- 05b CarbonBench models
- 05c CarbonBench test
- 06a tower failures against a noise floor
- 06b persistence across years
- 06c GPP and ET failure at the same towers and persistence of the median's bias
- 05 figures

The pipeline is CPU only. Stages 02, 04 and 05b are the slow ones. Each stage reads its paths from `FC_*` environment variables; `FC_ROOT` defaults to the current directory.

## Repository layout

```
src/fluxcp/        conformal methods, metrics, models, data handling
stages/            one script per pipeline stage, plus readers that print the tables
tests/             unit tests
configs/           model settings for stage 02
analysis/          figure scripts (with the figkit helper) and regional tables
figures/           figures as PDF and PNG, rebuilt by stage 05
data_manifest/     file list and MD5 sums for the Dataverse download
scripts/           download_data.py and run_pipeline.sh
```

## Citation

```bibtex
@software{sameen2026fluxconformal,
  author  = {Sameen, Mustafa},
  title   = {flux-conformal: conformal prediction intervals for upscaled carbon and water fluxes hold on average but fail at individual towers},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/mustafasameen/flux-conformal}
}
```

`CITATION.cff` gives the same reference.

## License

The code is released under the MIT License (see `LICENSE`). The FLUXtrapolation data is CC BY 4.0, TESSERA embeddings are CC0, and the benchmark code has its own terms.
