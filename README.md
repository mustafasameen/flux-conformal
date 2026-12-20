# flux-conformal

[![tests](https://github.com/mustafasameen/flux-conformal/actions/workflows/tests.yml/badge.svg)](https://github.com/mustafasameen/flux-conformal/actions/workflows/tests.yml)

Prediction intervals for daily gross primary production (GPP) and evapotranspiration (ET) at flux towers that no model has seen.

Averaged over held-out towers, conformal calibration brings these intervals close to 90% coverage, yet coverage falls far short of 90% at some towers. The repository tests whether weighting the towers used for calibration by their similarity to the target tower, in geography, in satellite embeddings or in the model's own predictors, reduces this coverage deficit, the average shortfall of tower coverage below 90%. On the towers of the first benchmark, FLUXtrapolation, only weighting by the model's predictors did better than giving the same weights to towers at random, for GPP in both splits. Its gain over widening every interval by the same amount was about 5% of the deficit and was not statistically significant after correction for multiple comparisons. That weighting was then tested at 210 towers from a second benchmark, CarbonFluxBench (CarbonBench below), under a design fixed before any of its flux values were read. Its estimated gain was 0.00 percentage points of coverage (90% interval -0.09 to +0.09). This interval rules out a gain as large as the one seen on the first towers but not one half that size, so the second test was inconclusive.

This code builds conformal 90% intervals for daily GPP and ET at held-out eddy-covariance towers of the FLUXtrapolation benchmark. Whole towers are held out, and calibration is done over towers rather than over days, using 10-fold site-grouped cross-fitting so that every calibration score comes from a model that never saw that tower. The repository compares these interval methods:

- quantile regression forest (QRF) bands and LightGBM quantile bands;
- conformalized quantile regression (CQR) on either model;
- a site-equal conformal threshold, hierarchical conformal prediction (HCP; Lee, Barber and Willett, arXiv 2306.06342), which gives each calibration tower the same weight;
- a GeoConformal-style threshold that weights calibration towers by distance to the test tower;
- an arm that adds TESSERA satellite-embedding features.

Coverage is scored tower by tower on the benchmark's own test sites, for a spatial split and a warm-site (TA40) split. The code also tests whether weighting the calibration towers by their similarity to the test tower, in geography, in TESSERA embeddings or in the model's own predictors, identifies the towers where coverage fails.

![Method overview: whole towers are held out, each calibration tower is scored by a model fitted without it, and coverage is checked tower by tower](figures/fig0_method.png)

## Main results

Coverage is the share of test days on which the observed flux falls inside a tower's 90% interval, and the coverage deficit is the mean shortfall of tower coverage below 0.90. Each split has 40 test towers: the spatial split holds out randomly selected towers, and the TA40 split holds out the 40 warmest towers. Each weighting rule is compared with uniform widening, which adds one amount to every interval so that the mean width equals the rule's.

- Averaged over towers, CQR on the QRF raised coverage in every split and flux, to 0.89 to 0.92 from 0.88 to 0.90 for the raw QRF quantiles (`fig2_ecdf`, `fig3_arms`). The Gneiting-Raftery interval score, which penalises both width and misses, showed no detectable change.
- The average hides failures at single towers. In the spatial split, five towers in the Sacramento-San Joaquin Delta, a cluster identified after the evaluation, had a mean CQR coverage for GPP of 0.70 against 0.92 at the other towers. In the TA40 split, one Utah grassland had a CQR coverage for GPP of 0.14 (`fig1_map`).

  ![Map of the 40 held-out towers in each split, coloured by CQR coverage of daily GPP; the poorly covered towers cluster in a few places, including the Sacramento-San Joaquin Delta](figures/fig1_map.png)

- Distance weighting raised GPP coverage in the Delta cluster to 0.78, against 0.75 from uniform widening alone. Over all 40 towers, it did not detectably reduce the coverage deficit at equal mean width in any split or flux (`fig4_delta`).

  ![GPP coverage at the five Delta towers under equal tower weights, uniform widening and distance weighting, with interval widths, and the change in coverage deficit over all 40 towers at equal mean width in each split and flux](figures/fig4_delta.png)

- As 16 principal-component covariates, the TESSERA embeddings did not detectably lower the per-tower root-mean-square error (RMSE) at held-out towers in any split or flux (`fig5_tessera`). Weighting by embedding similarity gave no detectable gain over a single shuffled copy of the embeddings for GPP in the spatial split, with weights close to uniform; this comparison is not plotted.
- Exploratory tests compared several weightings on the 167 calibration towers, which the two splits largely share (133 of 167). Each tower was left out in turn and its interval set from the other towers' scores (`fig6_permutation`). For GPP in both splits, weighting by similarity in the model's meteorological and satellite predictors lowered the deficit relative to uniform widening more than any of 1000 random reassignments of the same weights to towers. Because the splits share most calibration towers, the two results are not independent. The reassigned weights on average did worse than uniform widening. The gain of predictor-similarity weighting over uniform widening, about 5% of the deficit, was not significant after a Bonferroni correction for 12 comparisons (three weightings, two splits, two fluxes). Distance and embedding weighting did not beat the reassignments after the same correction. For ET, predictor similarity beat the reassignments only in the TA40 split (p = 0.003, below the corrected threshold of 0.05/12), without a detectable gain over uniform widening.

  ![Leave-one-tower-out contrasts of distance, TESSERA and predictor-similarity weighting against uniform widening, each shown against 1000 random reassignments of the same weights, for GPP and ET in both splits](figures/fig6_permutation.png)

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

Stage names are 00 download, 01 prepare, 02 models, 03 coverage, 03b and 03c controls, 03d RLCP (randomly localized conformal prediction) and width-matched uniform widening, 04 TESSERA fetch, 04b embedding features, 04c models on embedding features, 04e compare, 04f width-matched diagnostic, 03e locality, 03f property, 03fb permutation null, 05a CarbonBench fetch and audit, 05b CarbonBench models, 05c CarbonBench test, 05 figures. The pipeline is CPU only. Stages 02, 04 and 05b are the slow ones. Each stage reads its paths from `FC_*` environment variables; `FC_ROOT` defaults to the current directory.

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

## Citation

See `CITATION.cff`.

## License

The code is released under the MIT License (see `LICENSE`). The FLUXtrapolation data is CC BY 4.0, TESSERA embeddings are CC0, and the benchmark code has its own terms.
