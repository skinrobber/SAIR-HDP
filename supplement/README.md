# Supplementary material

## Current manuscript evidence

The [online manuscript supplement](manuscript_support.md) provides Tables S1-S19,
the complete comparison results and protocol notes. Each table has a downloadable
CSV in `tables/`. The current RQ5 controls appear in this order: **No target head
samples**, **No ensemble aggregation**, **Logistic boundary**. Earlier component
checks are included rather than discarded. `manuscript_tables_manifest.json`
records exact exports and hashes. No separate supplementary Word file is needed.

## Original reference-package documentation

The documentation below describes the original 480-case reference package,
including its historical source-row-removal control. The current manuscript's
ensemble-removal results and additional component checks are in the online
manuscript supplement linked above; they are not part of that original archive.

SAIR-HDP and its three manuscript ablations use a fixed inventory of 40 releases and 29 software systems.

- [Evaluation protocol](#evaluation-protocol)
- [Reference results](#reference-results)
- [Files and row indices](#files-and-row-indices)
- [Data sources and correspondence limits](#data-sources-and-correspondence-limits)

`metric_aliases.csv` lists the explicit metric dictionary. `metric_mapping.csv` audits every input column, including excluded and unmapped fields. Complete release/system tables and case records are in `results/reference/`.

## Evaluation protocol

### Inventory and information access

The pool contains AEEEM 5, NASA 6, PROMISE 15, JIRA 5 and DVG 9 releases. There are 38,663 observations and 6,283 defective observations across 29 software systems. The manifest in `data/manifest.csv` enumerates all files. The inventory was fixed for the manuscript evaluation; these systems had developmental exposure.

Each target release is stratified into 20% labeled observations and 80% test observations with `random_state=seed`. A second stratified split assigns 70% of the labeled observations to representation evidence. The classifier uses the complete labeled subset in the final fit. Integer rounding follows scikit-learn's split implementation. The three seeds are 11, 29 and 42.

All releases sharing the target's `software_system` key are excluded from source candidates, including releases in another dataset group. JIRA and DVG share upstream data and software systems. Dataset directory names do not define independent systems.

The final fit can use every target feature vector for medians, interquartile ranges and empirical percentiles. Supervised source ordering, direction agreement and anchor scoring use only the permitted evidence labels. Test labels return after prediction for evaluation and saved records.

### Anchors and source weights

The loader removes labels, identifiers, duplicated outcome columns and recorded bug-count columns. Numeric missing values remain missing until a fitted operation handles them. Unknown nonnumeric predictors raise an error.

Metric names map through the exact alias dictionary in `sair_hdp.py`. Counts, averages, maxima, ratios and individual Halstead measures have separate coordinates. Only the static CK/OO prefix has an explicit prefix rule. Historical WCHU/LDHH operators do not inherit the corresponding static aliases. The dictionary provides candidate name correspondence; it does not certify equal units or extraction definitions.

Candidate sources are ordered using evidence-label prevalence, source size and source class balance. At most ten sources with at least four overlapping anchors are admitted. Distribution gaps are computed after median filling and joint standardization on each source/evidence-target pair. Compatibility weights are normalized, raised to power 1.5 and refined by signed univariate AUC agreement. A direction comparison needs at least two nontrivial coordinates; otherwise its agreement value is 0.5.

Anchor scores combine source association (coefficient 0.75), target association (0.25) and source coverage (0.10). They are scoring coefficients, not a convex mixture. The top twenty coordinates are selected when more are available; the cap can be inactive. Missing project coordinates remain missing. Three views are concatenated: raw values, project-relative robust scores and right-sided empirical percentiles. For percentile views, missing values receive 0.5 and tied values share the upper empirical percentile. Raw and standardized missing values reach the fitted median imputer.

Each source observation receives raw sample weight `0.40 * normalized_source_weight`. Each labeled target observation receives raw weight `6.0`. A common rescaling makes their mean one. Large projects can have more total weight because the weights apply per observation. No oversampling is used in this fixed configuration. These weights enter tree fitting; they are not bootstrap sampling probabilities.

The classifier is ExtraTrees with 500 trees, `max_features="sqrt"`, minimum leaf size 4, bootstrap and OOB scoring enabled, and the case seed as `random_state`. A median imputer and RobustScaler precede it. Historical configuration fields remain in the model implementation, but the public runner exposes only the full method and the three ablations below.

### Whole-pipeline calibration

The labeled target subset is split into at most five stratified folds, limited by the minority-class count, using `random_state=seed+907`. Each fold refits source selection, weights, anchor scoring, representation and classifier on its permitted fit labels. A 70/30 split within those fit labels uses `random_state=seed+17` for the supervised representation evidence. Held-fold and outer-test labels are masked before fitting.

Every labeled target observation receives one held-fold score. With `m` labeled observations and `k` positives, the prevalence estimate is `(k+1)/(m+2)`. The decision cutoff is 0.90 times the empirical `(1-prevalence)` quantile of the held-fold scores, clipped to [0,1]. Quantiles use NumPy's default linear interpolation. The configuration name `oob_laplace` is retained from the recorded implementation; the published cutoff uses whole-pipeline held-fold scores. Classifier OOB scores do not choose between evaluation policies.

The complete labeled subset is then used to refit the final pipeline. The saved cutoff is applied to its test probabilities. An infeasible split raises an error; the runner does not silently increase the label budget. All 480 recorded cases are feasible.

### Three ablations

| Method identifier | Change |
| --- | --- |
| `No source head samples` | Remove source observations from classifier fitting; retain source-derived representation and weighting evidence |
| `No target head samples` | Remove target observations from classifier fitting; retain target evidence in upstream supervised steps and calibration |
| `Logistic boundary` | Use liblinear logistic regression with C=1 and max_iter=5000 in the same pipeline |

These controls change classifier observations or the classifier boundary. They do not remove every source/target information path. C is fixed; the runner performs no test-driven search.

### Aggregation and scope

AUC uses probabilities. Threshold metrics use the saved pipeline cutoff, with positive decisions at probability >= cutoff. G-Mean is the square root of recall times specificity. Undefined single-class AUC is NaN, and zero-denominator precision/recall/Pf use zero.

Average the three seeds within each release, releases within each software system, then the 29 systems. Component intervals resample paired system differences 10,000 times with replacement. The generator is reset to seed 20261208 for each ablation, with metric order AUC, G-Mean, F1, precision, recall, Pf. Intervals are the 2.5% and 97.5% quantiles.

Random splits, target-feature access, developmental exposure and uncertain metric correspondence limit extrapolation to unseen systems and chronological prediction. The package establishes reproducible calculations under this protocol. It does not establish general transfer benefit.

## Reference results

The following means use all 40 releases, seeds 11, 29 and 42, and 29 equally weighted software systems. There are 120 target-seed cases for each method. Values are rounded here for reading; the CSV files preserve numerical precision.

| Method | AUC | G-Mean | F1 | Precision | Recall | Pf |
| --- | --- | --- | --- | --- | --- | --- |
| SAIR-HDP | 0.7797 | 0.6456 | 0.4867 | 0.4384 | 0.5612 | 0.1895 |
| No source head samples | 0.7787 | 0.6435 | 0.4878 | 0.4379 | 0.5648 | 0.1944 |
| No target head samples | 0.7298 | 0.6038 | 0.4494 | 0.3987 | 0.5297 | 0.2191 |
| Logistic boundary | 0.7061 | 0.5661 | 0.4226 | 0.3929 | 0.5118 | 0.2434 |

Pf is the false-positive rate and is preferable when lower. The other five metrics are preferable when higher. Each method uses the same outer target-label/test splits, source eligibility policy and whole-pipeline calibration procedure.

### Paired component effects

The table reports full SAIR-HDP minus each ablation for AUC. The intervals resample paired system differences, using the protocol's fixed generator and 10,000 draws.

| Ablation | Full minus ablation AUC | 95% CI lower | 95% CI upper |
| --- | --- | --- | --- |
| No source head samples | 0.000958 | -0.003449 | 0.005101 |
| No target head samples | 0.049844 | 0.028562 | 0.074040 |
| Logistic boundary | 0.073627 | 0.050710 | 0.099710 |

Removing source classifier observations changes mean AUC by about 0.001, with an interval crossing zero. Its F1 is slightly higher than the full model. Removing target classifier observations or replacing ExtraTrees with logistic regression produces larger AUC differences in this evaluation. The source-observation control retains source-derived representation evidence; the target-observation control retains upstream target supervision. Their effects cannot be read as the contribution of all source information or all target information.

The six-metric intervals are in `results/reference/component_intervals.csv`. The intervals were checked against the manuscript analysis within 1e-12; the package retains one copy. The package does not add results for omitted methods.

### Reproduction checks

All 480 saved cases were checked against the dataset hashes, exact stratified partitions, labels, calibration quantiles, probabilities, confusion matrices and summaries. Sixteen regression tests passed. Independent retraining covered the full method and all three ablations on AEEEM/EQ and DVG/lucene-2.3.0 with seed 11. Maximum probability difference from the recorded results was 4.44e-16 (tolerance 1e-12). Source/anchor records and non-probability prediction fields agreed.

This is an eight-case retraining check alongside full saved-result verification. The entire 480-case experiment was not retrained while assembling this repository. The supplied experiment code can rerun cases or rebuild the result tables using the commands in the repository README.

## Files and row indices

`results/reference/raw_results.csv` has one row per method, target release and seed. `calibration` is always `pipeline_crossfit`; `label_budget` is 0.2 and `source_scope` is `system`. It records the threshold, counts, six metrics, Pd (equal to recall) and the confusion-matrix cells. Reference runtime measurements were omitted because they depend on the original execution machine.

The detailed records are distributed in `results/reference/cases.zip`. Within the archive, each case is stored at `cases/<group>__<release>/<seed>/<method_with_underscores>/`. Extracting the ZIP into `results/reference/` restores that directory structure. The archive changes packaging only; the prediction, fold and fit files retain their original bytes.

| File | Fields |
| --- | --- |
| `test_predictions.csv` | `index`, positive-class `probability`, true `label`, `crossfit_prediction` |
| `calibration_predictions.csv` | `index`, held-fold `probability`, true `label`, `fold` |
| `folds.json` | Per-fold fit, evidence, internal and held indices; source weights; ranked anchor scores |
| `final_fit.json` | Final fit, evidence and test indices; source weights and anchor scores |

Indices start at zero and refer to the row order of the data file identified by its SHA-256 in `data/manifest.csv`. ARFF indices count data records after the header. Do not sort, deduplicate or reformat data before replaying saved splits. No source-code filenames or entity identifiers are needed to interpret these row indices.

The `fit_idx` observations are the permitted labeled target subset for that fit. `evidence_idx` contains the 70% evidence subset used by upstream supervised steps. `internal_idx` is the remaining 30% within a calibration fit. It is retained to reconstruct the recorded partition; it is not the outer test set. `held_idx` identifies that fold's calibration observations. In the final fit, the outer test indices are `test_idx`.

Source entries record the project key, sample count, normalized project compatibility weight and distribution gap. For training, the compatibility weight is multiplied by 0.40 for each source observation. Anchor entries record rank, score and whether the coordinate was selected. Source/anchor records refer to the same case and seed as their containing directory.

`execution.csv` records whether an original case was retrained or reused after verifying identical ordered inputs. It is retained as lineage, not a new measurement. `provenance.json` records the hashes of the original evidence and code from which the selected records were extracted. It does not claim that the edited reader package has the same file bytes as its source.

`component_intervals.csv` contains the three component contrasts, recomputed from the supplied case results and checked against the recorded manuscript analysis. `delta` means full SAIR-HDP minus the ablation. For Pf a negative value favors SAIR-HDP. Reporting files contain descriptive means and bootstrap intervals, without borrowed comparisons against absent methods.

Fresh runs also save a manifest, readable source snapshot, elapsed times and completion counts. The manifest uses repository-relative code filenames and project keys, so moving a complete run does not introduce machine-specific path keys. Failed attempts are appended to `failures.csv` and retried on resume.

## Data sources and correspondence limits

The package preserves the 40 numeric benchmark files used for the fixed manuscript evaluation. `data/manifest.csv` records their SHA-256 hashes, row counts, predictor counts, software-system keys and source-verification status.

| Collection | Releases | Source record |
| --- | ---: | --- |
| AEEEM | 5 | Retained benchmark ARFF copies; exact upstream bytes and redistribution terms remain unverified |
| NASA | 6 | Retained benchmark ARFF copies; exact upstream bytes and redistribution terms remain unverified |
| PROMISE | 15 | Retained benchmark ARFF copies; exact upstream bytes and redistribution terms remain unverified |
| JIRA | 5 | Versioned Rnalytica author-data projections, with upstream URLs and Git blob IDs in the manifest |
| DVG | 9 | Restored upstream row order and precision, projected to the retained predictor columns |

For JIRA/DVG the verified upstream tree is `1931ca6537b00234b80e3d96f6c76c97524841f2` in [awsm-research/Rnalytica](https://github.com/awsm-research/Rnalytica/tree/1931ca6537b00234b80e3d96f6c76c97524841f2). The associated data study is identified by [DOI 10.1109/ICSE.2019.00075](https://doi.org/10.1109/ICSE.2019.00075). The manifest's upstream blob refers to the original upstream CSV; its SHA-256 refers to the supplied projection. These are different objects.

The JIRA projection is unchanged for the retained files. DVG uses the restored original observation order and numeric precision, retaining the input columns of this evaluation and excluding filename, version and auxiliary Label fields. Earlier truncated/reconstructed DVG files do not reproduce the current splits and must not be substituted. The shared upstream does not make JIRA and DVG independent confirmation collections.

The loader removes outcome columns and identifiers before producing the predictor matrix. The per-column audit in `metric_mapping.csv` includes these removals. An anchor assignment means that a metric name matches an explicit rule. Cross-extractor units, scope and measurement definitions still need external confirmation.

In particular, NASA `NUMBER_OF_LINES` and `LOC_TOTAL` need not measure the same quantity even though the retained dictionary groups them as `loc`. This known limitation is preserved to reproduce the manuscript's model; correcting it would define a different experiment. Historical feature timing and label construction also limit causal or prospective interpretations.

The Rnalytica software package declares GPL (>=2). This statement does not certify that every downstream dataset projection has the same redistribution grant. The supplied files retain upstream rights; this repository does not grant a new license over them. See [the licensing note](../README.md#licensing).
