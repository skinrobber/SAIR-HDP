# Online supplementary material

Companion evidence for the SAIR-HDP manuscript. Tables S1-S19 and the
evaluation notes are provided here rather than as a separate Word document.
The main RQ5 order is No target head samples, No ensemble aggregation,
and Logistic boundary. Earlier small or unfavorable controls remain included.

Tables are also downloadable as CSV; all cell values retain their recorded
precision and wording. No experiments or statistics were recalculated.

## S1 Evaluation settings

The comparison includes FD-HDP, MSMDA, KSETE and SMOTUNED on 40 target versions from 29 systems, and ARRAY, MBL-CPDP and FLR on the matched homogeneous subset of 37 versions from 26 systems. Every evaluation uses seeds 11, 29 and 42 and protected 20/80 labeled/test outer partitions. Other releases of the target software system are excluded from sources. No performance-based target selection is applied. The original prediction records and controls omitted from the main baseline set remain archived. Each added CPDP method contributes 111 verified target-seed prediction records, with no publication-value substitution.

The HDP implementations retain the previously verified source policies and decision rules. FD-HDP uses fixed alpha, detached compression, 50 pretraining epochs and 100 fine-tuning epochs, with its internal-validation G-Mean cutoff; KSETE retains native CPU fitting and cutoff; MSMDA retains its internal split and greedy recruitment. SAIR-HDP refit every supervised upstream step within calibration folds. Feature-only transductive information is distinguished from permitted target labels.

ARRAY uses the HNTong/ARRAY-master author repository at commit 796eae448aa894f5d0f9370f707d61b0701be999, linked to the JSS 2023 article (doi:10.1016/j.jss.2023.111721). Git blob and SHA-256 hashes verify acquired files. Feature columns are sorted by name; all exact-schema, different-system source projects are concatenated before passing a single matrix to the native method. This pooling policy extends the single-source input interface without changing native formulas. Source defect ratio above 0.45 or source size below 80 activates native ManualDown. Otherwise, native SMOTE_02, minepy MIC, instance weights, Fayyad-Irani discretization and default sigma=1 are retained. No target outcomes select sources or parameters.

Native ARRAY accepts a labeled target matrix for assertions and evaluation. Actual target labels are replaced by alternating 0/1 placeholders before this call; actual test labels only reach the external metric evaluator. Both the native/exported scores and the cached/uncached discretization versions agree exactly in smoke checks; flipping placeholder labels leaves scores unchanged. Per-feature discretization walls are cached outside the target-row loop without changing their calculation. ManualDown retains its native binary LOC-rank scores and the top-half decision, rather than substituting continuous LOC values to increase AUC. Native SMOTE resets its own seed to one, so one fixed source fit predicts each target and is evaluated under the three existing outer test splits.

SMOTUNED uses the unchanged DE class and sampler from ai-se/Smote_tune, the repository linked by the ICSE paper, at commit 73892aed0f7cb50ad9602de6289cdeadc68ab70e. Native definitions are extracted with Python AST to avoid obsolete imports and the original driver; Git blob hashes verify their identity. The driver settings F=0.7, CR=0.3, population ten and three generations give 40 validation evaluations. Probability AUC is the fixed objective, consistent with the publication's recommendation when a single tuning objective is used. The native fourth parameter is retained but does not affect synthesis. Parameters are m in {50,100,200,400}, Minkowski r in {1,...,5} and neighbors k in {5,...,20}. The code generates m positive observations and retains at most m negatives when positives are the minority. Thus m follows the released code's absolute-count semantics, rather than interpreting the article's percentage description. Fewer than three training positives disables synthesis. Search uses only the permitted labeled rows' 70/30 internal split; selected settings are refitted on all 20% labeled rows. Random generators are seeded before search and before final synthesis. RF uses 100 entropy trees, sqrt features and cutoff 0.5; the tree count is fixed explicitly under scikit-learn 1.6.1. Probability-score export and protected splitting are evaluation adaptations, not exact reproduction of the original article's environment or splits.

MBL-CPDP uses the COLA-Laboratory/MBL-CPDP author release at commit 6fa0d333afff5c4699c3c3c2dcd9cf20bf821eaf (IEEE TSE 2025, doi:10.1109/TSE.2025.3577808). The pristine files remain unchanged. Protected interfaces replace the native NNfilter/MCWs target train/test split with the permitted fit/validation partition, and restrict GIS training chromosomes to permitted target fit rows. Search sees 14% target fit and 6% target validation rows; final refitting exposes the complete permitted 20% and only unlabeled outer test features. Validation AUC follows native hard decisions. Final export retains the native classification vector and reads available ranking scores: classifier probabilities or decision scores, FSS pre-threshold vote fractions, and HISNN classifier scores on classifier-decided rows with native labels on unanimous-neighbor rows. Unsupported internal paths retain hard scores; each case records its score type. The native 3,200/400-second search stages, population ten, five lower evaluations and 20-second lower-call limit are retained. A single upper worker per task services the native search jobs to limit memory. This is a resource-constrained protocol rerun, not identical parallel optimizer scheduling. Final Pareto selection uses highest validation AUC with a lexical-location tie break. A fresh process refits the selected pipeline with seed equal to the outer seed plus 907, isolating its random state from surviving native timeout threads. Cached earlier same-process predictions remain archived but do not enter the final comparison. Repeated isolated fits and available score adapters are checked independently. No outer test labels enter the optimizer input archive. Synthetic split, Windows-spawn, parameter-decoding and placeholder-label invariance checks are archived.

Native MBL timeout threads can still update shared search dictionaries when ensemble selection begins. The compatibility wrapper takes atomic manager-dictionary snapshots before native ensemble selection to avoid iteration-time key races. The optimizer, search spaces and selection objective are unchanged; the pristine author files are not edited. The failed native case, its logs and the subsequent retry remain archived. A regression test checks that snapshot construction does not perform a live per-key traversal.

Across the 111 MBL reruns, score exports comprise 57 generic continuous-score paths, 9 CDE classifier-score paths, 11 FSS vote fractions, 7 HISNN hybrid scores and 27 binary-only paths. Binary-only AUC includes the resulting score ties. Score granularity is an implementation limitation of this comparison, not evidence that every selected MBL learner lacks continuous outputs. The per-case export type is preserved with the predictions.

FLR uses posl/SANER2023_CPDPwithFL at commit 75f1f157b05908310de104dd7c05d9b27d7897f5 (SANER 2023, doi:10.1109/SANER56733.2023.00052). Git-blob verification pins the author model and driver. The classifier is one zero-initialized sigmoid unit with binary cross-entropy, local SGD 0.1, batch 20, streaming shuffle buffer 500, 100 local repeats, 99 federation rounds and example-count-weighted FedAvg with server SGD 1.0. Every eligible source project is one client. Source scaling is project-local min-max; target scaling uses its unlabeled feature distribution. The fixed study rows are retained rather than applying the driver's LOC-zero and missing-value row deletion. Constant source columns map to zero rather than deleting all source rows through division-by-zero missing values. No target labels enter fitting; cutoff is 0.5. The Numba CUDA executor retains these update formulas rather than running the original TensorFlow Federated service. An independent CPU implementation checks ordered and production-shuffled updates, and the unmodified author Keras constructor independently verifies BCE/SGD updates (maximum absolute difference 9.32e-9). The production shuffle uses a deterministic xorshift generator, not TensorFlow's random-number stream. The CUDA/CPU comparison therefore establishes numerical fidelity of the update calculation, not identity to the original distributed runtime or privacy guarantees.

Outcomes average seeds within each version, then versions within each software system. Average and Median summarize equally weighted systems. Win/tie/lose compares unrounded system means using a common absolute tolerance of 0.02 on the 0-1 metric scale, not a 2% relative change. Absolute differences of at most 0.02, including the boundary, are ties. Beyond that range, higher values count as wins except for Pf, where lower is preferable; differences in the opposite direction are losses. Counts are from SAIR-HDP's perspective and total 29 systems for HDP/WPDP or 26 for CPDP. Ties describe this chosen tolerance, not statistical or validated practical equivalence. Table display precision does not affect decisions. Means, medians, Improve, deltas and intervals are unchanged. Tables S2-S13 retain all version outcomes; Table S15 reports mean differences for the three RQ5 controls and 95% intervals from 10,000 system bootstrap resamples.

### Table S1. Complete target inventory

[Download Table S1 as CSV](tables/table_s01.csv)

| Dataset | Project | Language | Number of<br>metrics | Total number<br>of samples | Number of<br>defective samples | Defect rate<br>(%) | Imbalance rate<br>(%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AEEEM | EQ | Java | 56 | 324 | 129 | 39.81 | 66.15 |
| AEEEM | JDT | Java | 56 | 997 | 206 | 20.66 | 26.04 |
| AEEEM | Lucene | Java | 56 | 691 | 64 | 9.26 | 10.21 |
| AEEEM | Mylyn | Java | 56 | 1,862 | 245 | 13.16 | 15.15 |
| AEEEM | PDE | Java | 56 | 1,497 | 209 | 13.96 | 16.23 |
| NASA | cm1 | C | 37 | 327 | 42 | 12.84 | 14.74 |
| NASA | KC1 | C++ | 21 | 2,095 | 325 | 15.51 | 18.36 |
| NASA | mw1 | C | 37 | 253 | 27 | 10.67 | 11.95 |
| NASA | PC1 | C | 21 | 1,109 | 77 | 6.94 | 7.46 |
| NASA | PC3 | C | 37 | 1,077 | 134 | 12.44 | 14.21 |
| NASA | PC4 | C | 37 | 1,458 | 178 | 12.21 | 13.91 |
| PROMISE | ant-1.3 | Java | 20 | 125 | 20 | 16.00 | 19.05 |
| PROMISE | camel-1.6 | Java | 20 | 965 | 188 | 19.48 | 24.20 |
| PROMISE | ivy-2.0 | Java | 20 | 352 | 40 | 11.36 | 12.82 |
| PROMISE | jedit-4.1 | Java | 20 | 312 | 79 | 25.32 | 33.91 |
| PROMISE | log4j-1.2 | Java | 20 | 205 | 189 | 92.20 | 1181.25 |
| PROMISE | lucene-2.4 | Java | 20 | 340 | 203 | 59.71 | 148.18 |
| PROMISE | poi-2.0 | Java | 20 | 314 | 37 | 11.78 | 13.36 |
| PROMISE | poi-3.0 | Java | 20 | 442 | 281 | 63.57 | 174.53 |
| PROMISE | prop-6 | NR | 20 | 660 | 66 | 10.00 | 11.11 |
| PROMISE | synapse-1.2 | Java | 20 | 269 | 86 | 31.97 | 46.99 |
| PROMISE | tomcat | Java | 20 | 858 | 77 | 8.97 | 9.86 |
| PROMISE | velocity-1.4 | Java | 20 | 196 | 147 | 75.00 | 300.00 |
| PROMISE | velocity-1.6 | Java | 20 | 229 | 78 | 34.06 | 51.66 |
| PROMISE | xalan-2.4 | Java | 20 | 723 | 110 | 15.21 | 17.94 |
| PROMISE | xerces-1.2 | Java | 20 | 440 | 71 | 16.14 | 19.24 |
| JIRA | activemq-5.0.0 | Java | 65 | 1,884 | 293 | 15.55 | 18.42 |
| JIRA | derby-10.5.1.1 | Java | 65 | 2,705 | 383 | 14.16 | 16.49 |
| JIRA | groovy-1_6_BETA_1 | Java | 65 | 821 | 70 | 8.53 | 9.32 |
| JIRA | hbase-0.94.0 | Java | 65 | 1,059 | 218 | 20.59 | 25.92 |
| JIRA | hive-0.9.0 | Java | 65 | 1,416 | 283 | 19.99 | 24.98 |
| DVG | activemq-5.1.0 | Java | 65 | 1,970 | 154 | 7.82 | 8.48 |
| DVG | activemq-5.2.0 | Java | 65 | 2,040 | 219 | 10.74 | 12.03 |
| DVG | activemq-5.3.0 | Java | 65 | 2,367 | 258 | 10.90 | 12.23 |
| DVG | camel-1.4.0 | Java | 65 | 1,515 | 285 | 18.81 | 23.17 |
| DVG | groovy-1.6Beta2 | Java | 65 | 884 | 76 | 8.60 | 9.41 |
| DVG | jruby-1.1 | Java | 65 | 731 | 87 | 11.90 | 13.51 |
| DVG | jruby-1.4.0 | Java | 65 | 978 | 180 | 18.40 | 22.56 |
| DVG | lucene-2.3.0 | Java | 65 | 805 | 196 | 24.35 | 32.18 |
| DVG | lucene-2.9.0 | Java | 65 | 1,368 | 273 | 19.96 | 24.93 |

Defect rate (%) = 100 * defective / total. Imbalance rate (%) = 100 * defective / nondefective; values above 100 indicate a defective majority. Language concerns the measured artifacts. NR indicates that the available project metadata does not verify the language. The 40 versions contain 38,663 entities, including 6,283 defective entities; their pooled defect rate is 16.25%. Pooled counts do not define the system-macro metric average.

### Table S2. AUC by target project version

[Download Table S2 as CSV](tables/table_s02.csv)

| Dataset | Project / Version | FD-HDP | MSMDA | KSETE | SMOTUNED | SAIR-HDP |
| --- | --- | --- | --- | --- | --- | --- |
| AEEEM | EQ | 0.8117 | 0.6462 | 0.3912 | 0.7999 | 0.8412 |
| AEEEM | JDT | 0.7634 | 0.8017 | 0.7720 | 0.8352 | 0.8251 |
| AEEEM | Lucene | 0.7247 | 0.7761 | 0.7668 | 0.7718 | 0.7647 |
| AEEEM | Mylyn | 0.6917 | 0.6194 | 0.6799 | 0.7890 | 0.7783 |
| AEEEM | PDE | 0.6924 | 0.7554 | 0.7006 | 0.7293 | 0.7682 |
| NASA | cm1 | 0.6524 | 0.6884 | 0.5961 | 0.6862 | 0.6870 |
| NASA | KC1 | 0.7424 | 0.7586 | 0.7347 | 0.7492 | 0.7921 |
| NASA | mw1 | 0.6477 | 0.7458 | 0.6905 | 0.6769 | 0.7168 |
| NASA | PC1 | 0.6083 | 0.7577 | 0.7200 | 0.8155 | 0.8533 |
| NASA | PC3 | 0.6353 | 0.7952 | 0.6626 | 0.7977 | 0.8084 |
| NASA | PC4 | 0.7097 | 0.7930 | 0.5920 | 0.8776 | 0.8696 |
| PROMISE | ant-1.3 | 0.7116 | 0.7336 | 0.5506 | 0.7462 | 0.7641 |
| PROMISE | camel-1.6 | 0.5930 | 0.6272 | 0.5838 | 0.6703 | 0.6798 |
| PROMISE | ivy-2.0 | 0.7160 | 0.7917 | 0.3237 | 0.7909 | 0.8034 |
| PROMISE | jedit-4.1 | 0.6982 | 0.7577 | 0.7044 | 0.7945 | 0.8317 |
| PROMISE | log4j-1.2 | 0.4986 | 0.3739 | 0.4736 | 0.6321 | 0.6140 |
| PROMISE | lucene-2.4 | 0.6626 | 0.6867 | 0.3568 | 0.7308 | 0.7377 |
| PROMISE | poi-2.0 | 0.6901 | 0.7786 | 0.6620 | 0.7560 | 0.7680 |
| PROMISE | poi-3.0 | 0.7940 | 0.8110 | 0.3249 | 0.8670 | 0.8737 |
| PROMISE | prop-6 | 0.6310 | 0.7300 | 0.6663 | 0.6409 | 0.6775 |
| PROMISE | synapse-1.2 | 0.7182 | 0.7434 | 0.4366 | 0.7766 | 0.7957 |
| PROMISE | tomcat | 0.6667 | 0.7982 | 0.7581 | 0.7670 | 0.8048 |
| PROMISE | velocity-1.4 | 0.7587 | 0.7131 | 0.7475 | 0.8166 | 0.8008 |
| PROMISE | velocity-1.6 | 0.6362 | 0.6819 | 0.5288 | 0.7357 | 0.7329 |
| PROMISE | xalan-2.4 | 0.6391 | 0.7714 | 0.6724 | 0.7655 | 0.7919 |
| PROMISE | xerces-1.2 | 0.5683 | 0.5202 | 0.5191 | 0.6996 | 0.6841 |
| JIRA | activemq-5.0.0 | 0.7916 | 0.8607 | 0.8175 | 0.8927 | 0.8438 |
| JIRA | derby-10.5.1.1 | 0.7315 | 0.8018 | 0.7412 | 0.7986 | 0.7769 |
| JIRA | groovy-1_6_BETA_1 | 0.7332 | 0.8176 | 0.7056 | 0.8541 | 0.7957 |
| JIRA | hbase-0.94.0 | 0.7123 | 0.8203 | 0.6579 | 0.8331 | 0.7762 |
| JIRA | hive-0.9.0 | 0.7202 | 0.7946 | 0.7252 | 0.8599 | 0.8475 |
| DVG | activemq-5.1.0 | 0.6407 | 0.8424 | 0.7772 | 0.8173 | 0.8026 |
| DVG | activemq-5.2.0 | 0.7646 | 0.8857 | 0.1861 | 0.8784 | 0.8040 |
| DVG | activemq-5.3.0 | 0.7574 | 0.8188 | 0.2356 | 0.8160 | 0.7916 |
| DVG | camel-1.4.0 | 0.6686 | 0.7785 | 0.7075 | 0.7855 | 0.7238 |
| DVG | groovy-1.6Beta2 | 0.6778 | 0.7933 | 0.6858 | 0.8480 | 0.7940 |
| DVG | jruby-1.1 | 0.7710 | 0.8781 | 0.8077 | 0.8799 | 0.8788 |
| DVG | jruby-1.4.0 | 0.7453 | 0.8300 | 0.7517 | 0.8402 | 0.8373 |
| DVG | lucene-2.3.0 | 0.8407 | 0.9086 | 0.6837 | 0.9278 | 0.7679 |
| DVG | lucene-2.9.0 | 0.6613 | 0.7655 | 0.6502 | 0.7743 | 0.7304 |
| Average | Average | 0.6883 | 0.7410 | 0.6255 | 0.7772 | 0.7797 |
| Median | Median | 0.7055 | 0.7586 | 0.6626 | 0.7909 | 0.7921 |
| Improve (%) | Improve (%) | +13.27% | +5.22% | +24.65% | +0.31% | - |
| Win/tie/lose | Win/tie/lose | 29/0/0 | 15/8/6 | 28/1/0 | 9/14/6 | - |

### Table S3. G-Mean by target project version

[Download Table S3 as CSV](tables/table_s03.csv)

| Dataset | Project / Version | FD-HDP | MSMDA | KSETE | SMOTUNED | SAIR-HDP |
| --- | --- | --- | --- | --- | --- | --- |
| AEEEM | EQ | 0.6164 | 0.5407 | 0.3108 | 0.7272 | 0.7577 |
| AEEEM | JDT | 0.6275 | 0.7372 | 0.6460 | 0.7546 | 0.7273 |
| AEEEM | Lucene | 0.6332 | 0.7160 | 0.7150 | 0.5737 | 0.6033 |
| AEEEM | Mylyn | 0.5894 | 0.6123 | 0.6255 | 0.7071 | 0.6373 |
| AEEEM | PDE | 0.4825 | 0.6816 | 0.6220 | 0.6567 | 0.6443 |
| NASA | cm1 | 0.4085 | 0.6225 | 0.5695 | 0.4777 | 0.5277 |
| NASA | KC1 | 0.6483 | 0.7087 | 0.6632 | 0.6690 | 0.6490 |
| NASA | mw1 | 0.5363 | 0.6841 | 0.6399 | 0.5401 | 0.6485 |
| NASA | PC1 | 0.4435 | 0.6809 | 0.5683 | 0.6542 | 0.7232 |
| NASA | PC3 | 0.4765 | 0.7245 | 0.6195 | 0.7060 | 0.6477 |
| NASA | PC4 | 0.6078 | 0.7003 | 0.5692 | 0.7859 | 0.7390 |
| PROMISE | ant-1.3 | 0.2668 | 0.6336 | 0.5072 | 0.6292 | 0.7175 |
| PROMISE | camel-1.6 | 0.5132 | 0.5872 | 0.5501 | 0.5978 | 0.5825 |
| PROMISE | ivy-2.0 | 0.5088 | 0.6984 | 0.0000 | 0.6872 | 0.7071 |
| PROMISE | jedit-4.1 | 0.5640 | 0.6800 | 0.6375 | 0.7305 | 0.7515 |
| PROMISE | log4j-1.2 | 0.3622 | 0.3660 | 0.0000 | 0.1849 | 0.0925 |
| PROMISE | lucene-2.4 | 0.4009 | 0.6145 | 0.1914 | 0.6658 | 0.6266 |
| PROMISE | poi-2.0 | 0.1985 | 0.6892 | 0.5329 | 0.6308 | 0.6538 |
| PROMISE | poi-3.0 | 0.7313 | 0.7636 | 0.2844 | 0.7829 | 0.7514 |
| PROMISE | prop-6 | 0.5073 | 0.6796 | 0.6242 | 0.5037 | 0.4903 |
| PROMISE | synapse-1.2 | 0.5051 | 0.6821 | 0.4088 | 0.7084 | 0.7534 |
| PROMISE | tomcat | 0.5957 | 0.7334 | 0.7095 | 0.5553 | 0.6259 |
| PROMISE | velocity-1.4 | 0.6541 | 0.6573 | 0.1678 | 0.6649 | 0.6973 |
| PROMISE | velocity-1.6 | 0.6062 | 0.6395 | 0.5283 | 0.6602 | 0.6726 |
| PROMISE | xalan-2.4 | 0.5377 | 0.6975 | 0.4116 | 0.6464 | 0.6398 |
| PROMISE | xerces-1.2 | 0.3164 | 0.4830 | 0.4676 | 0.5513 | 0.5380 |
| JIRA | activemq-5.0.0 | 0.7180 | 0.7874 | 0.7017 | 0.8016 | 0.7144 |
| JIRA | derby-10.5.1.1 | 0.6251 | 0.7476 | 0.6560 | 0.7169 | 0.6502 |
| JIRA | groovy-1_6_BETA_1 | 0.6259 | 0.7430 | 0.5868 | 0.6816 | 0.6742 |
| JIRA | hbase-0.94.0 | 0.5418 | 0.7507 | 0.5083 | 0.7527 | 0.6638 |
| JIRA | hive-0.9.0 | 0.5684 | 0.7423 | 0.4984 | 0.7547 | 0.7489 |
| DVG | activemq-5.1.0 | 0.5379 | 0.7762 | 0.6821 | 0.6758 | 0.6043 |
| DVG | activemq-5.2.0 | 0.5985 | 0.7979 | 0.1477 | 0.7936 | 0.6445 |
| DVG | activemq-5.3.0 | 0.6209 | 0.7465 | 0.0588 | 0.7177 | 0.6181 |
| DVG | camel-1.4.0 | 0.4816 | 0.7033 | 0.6163 | 0.7104 | 0.6266 |
| DVG | groovy-1.6Beta2 | 0.5042 | 0.7158 | 0.5726 | 0.6889 | 0.5405 |
| DVG | jruby-1.1 | 0.6344 | 0.7892 | 0.7526 | 0.7799 | 0.7837 |
| DVG | jruby-1.4.0 | 0.6367 | 0.7498 | 0.6736 | 0.7428 | 0.7331 |
| DVG | lucene-2.3.0 | 0.6534 | 0.8253 | 0.5988 | 0.8705 | 0.6777 |
| DVG | lucene-2.9.0 | 0.5316 | 0.6829 | 0.5799 | 0.6825 | 0.6442 |
| Average | Average | 0.5277 | 0.6756 | 0.5109 | 0.6557 | 0.6456 |
| Median | Median | 0.5418 | 0.6975 | 0.5692 | 0.6872 | 0.6490 |
| Improve (%) | Improve (%) | +22.34% | -4.45% | +26.37% | -1.54% | - |
| Win/tie/lose | Win/tie/lose | 26/2/1 | 9/4/16 | 22/4/3 | 9/9/11 | - |

### Table S4. F1 by target project version

[Download Table S4 as CSV](tables/table_s04.csv)

| Dataset | Project / Version | FD-HDP | MSMDA | KSETE | SMOTUNED | SAIR-HDP |
| --- | --- | --- | --- | --- | --- | --- |
| AEEEM | EQ | 0.5374 | 0.5262 | 0.3852 | 0.6915 | 0.7119 |
| AEEEM | JDT | 0.4630 | 0.5567 | 0.5066 | 0.5989 | 0.5827 |
| AEEEM | Lucene | 0.3166 | 0.3273 | 0.3271 | 0.2947 | 0.3780 |
| AEEEM | Mylyn | 0.3224 | 0.3048 | 0.3376 | 0.3830 | 0.4192 |
| AEEEM | PDE | 0.3130 | 0.3896 | 0.3368 | 0.3760 | 0.4142 |
| NASA | cm1 | 0.2555 | 0.3157 | 0.2756 | 0.2338 | 0.2662 |
| NASA | KC1 | 0.3942 | 0.4578 | 0.4333 | 0.3946 | 0.4246 |
| NASA | mw1 | 0.2441 | 0.3174 | 0.2889 | 0.3007 | 0.3651 |
| NASA | PC1 | 0.1591 | 0.2350 | 0.2309 | 0.3274 | 0.4243 |
| NASA | PC3 | 0.2554 | 0.3860 | 0.3052 | 0.4024 | 0.3911 |
| NASA | PC4 | 0.3107 | 0.3613 | 0.2451 | 0.4739 | 0.4967 |
| PROMISE | ant-1.3 | 0.2959 | 0.3662 | 0.2653 | 0.4291 | 0.4557 |
| PROMISE | camel-1.6 | 0.3454 | 0.3570 | 0.3209 | 0.3814 | 0.3770 |
| PROMISE | ivy-2.0 | 0.2747 | 0.3424 | 0.0000 | 0.4160 | 0.4372 |
| PROMISE | jedit-4.1 | 0.4119 | 0.5275 | 0.4781 | 0.5837 | 0.6044 |
| PROMISE | log4j-1.2 | 0.5342 | 0.7003 | 0.9406 | 0.9608 | 0.9586 |
| PROMISE | lucene-2.4 | 0.6990 | 0.6487 | 0.6917 | 0.7367 | 0.7443 |
| PROMISE | poi-2.0 | 0.2298 | 0.3448 | 0.2250 | 0.4156 | 0.3906 |
| PROMISE | poi-3.0 | 0.7817 | 0.7912 | 0.5282 | 0.8402 | 0.8402 |
| PROMISE | prop-6 | 0.2058 | 0.2894 | 0.2475 | 0.2411 | 0.2470 |
| PROMISE | synapse-1.2 | 0.3815 | 0.5806 | 0.3902 | 0.6096 | 0.6664 |
| PROMISE | tomcat | 0.2220 | 0.3192 | 0.3217 | 0.2880 | 0.3819 |
| PROMISE | velocity-1.4 | 0.8725 | 0.7379 | 0.8525 | 0.8953 | 0.8934 |
| PROMISE | velocity-1.6 | 0.5144 | 0.5537 | 0.4042 | 0.5812 | 0.5842 |
| PROMISE | xalan-2.4 | 0.3043 | 0.4086 | 0.2794 | 0.4045 | 0.4361 |
| PROMISE | xerces-1.2 | 0.1880 | 0.2300 | 0.2493 | 0.3198 | 0.3200 |
| JIRA | activemq-5.0.0 | 0.5069 | 0.5265 | 0.4146 | 0.5592 | 0.5211 |
| JIRA | derby-10.5.1.1 | 0.3804 | 0.4662 | 0.3461 | 0.4531 | 0.4314 |
| JIRA | groovy-1_6_BETA_1 | 0.3028 | 0.3277 | 0.2619 | 0.4240 | 0.3850 |
| JIRA | hbase-0.94.0 | 0.3908 | 0.5580 | 0.3219 | 0.5949 | 0.4859 |
| JIRA | hive-0.9.0 | 0.3985 | 0.5484 | 0.3384 | 0.5848 | 0.5842 |
| DVG | activemq-5.1.0 | 0.1820 | 0.3318 | 0.2977 | 0.3285 | 0.3457 |
| DVG | activemq-5.2.0 | 0.3328 | 0.4610 | 0.0205 | 0.4868 | 0.3836 |
| DVG | activemq-5.3.0 | 0.3772 | 0.3889 | 0.0097 | 0.3439 | 0.3965 |
| DVG | camel-1.4.0 | 0.3005 | 0.4773 | 0.4100 | 0.4832 | 0.4218 |
| DVG | groovy-1.6Beta2 | 0.2241 | 0.2941 | 0.2498 | 0.4049 | 0.3085 |
| DVG | jruby-1.1 | 0.3392 | 0.4765 | 0.4811 | 0.5875 | 0.5958 |
| DVG | jruby-1.4.0 | 0.4634 | 0.5548 | 0.4848 | 0.5412 | 0.5552 |
| DVG | lucene-2.3.0 | 0.5281 | 0.6785 | 0.4402 | 0.7685 | 0.5277 |
| DVG | lucene-2.9.0 | 0.3442 | 0.4653 | 0.3872 | 0.4856 | 0.4425 |
| Average | Average | 0.3535 | 0.4345 | 0.3545 | 0.4774 | 0.4867 |
| Median | Median | 0.3230 | 0.4171 | 0.3368 | 0.4296 | 0.4361 |
| Improve (%) | Improve (%) | +37.69% | +12.01% | +37.31% | +1.95% | - |
| Win/tie/lose | Win/tie/lose | 28/1/0 | 20/4/5 | 25/4/0 | 14/10/5 | - |

### Table S5. Precision by target project version

[Download Table S5 as CSV](tables/table_s05.csv)

| Dataset | Project / Version | FD-HDP | MSMDA | KSETE | SMOTUNED | SAIR-HDP |
| --- | --- | --- | --- | --- | --- | --- |
| AEEEM | EQ | 0.6999 | 0.5505 | 0.3257 | 0.6144 | 0.7083 |
| AEEEM | JDT | 0.4039 | 0.4731 | 0.5644 | 0.5442 | 0.5652 |
| AEEEM | Lucene | 0.2424 | 0.2147 | 0.2148 | 0.2462 | 0.3700 |
| AEEEM | Mylyn | 0.2428 | 0.2130 | 0.2536 | 0.2574 | 0.3881 |
| AEEEM | PDE | 0.2196 | 0.2831 | 0.2497 | 0.2827 | 0.3661 |
| NASA | cm1 | 0.1693 | 0.2230 | 0.2008 | 0.2044 | 0.2180 |
| NASA | KC1 | 0.2979 | 0.3578 | 0.3674 | 0.2813 | 0.3699 |
| NASA | mw1 | 0.1496 | 0.2055 | 0.1914 | 0.2757 | 0.2893 |
| NASA | PC1 | 0.1578 | 0.1430 | 0.1666 | 0.2536 | 0.3426 |
| NASA | PC3 | 0.1862 | 0.2587 | 0.2144 | 0.2977 | 0.3269 |
| NASA | PC4 | 0.2335 | 0.2428 | 0.1601 | 0.3400 | 0.4151 |
| PROMISE | ant-1.3 | 0.1744 | 0.2486 | 0.1684 | 0.4120 | 0.3386 |
| PROMISE | camel-1.6 | 0.2410 | 0.2646 | 0.2499 | 0.3117 | 0.3400 |
| PROMISE | ivy-2.0 | 0.2817 | 0.2258 | 0.0000 | 0.3347 | 0.3516 |
| PROMISE | jedit-4.1 | 0.4450 | 0.4530 | 0.4084 | 0.5042 | 0.5061 |
| PROMISE | log4j-1.2 | 0.9148 | 0.8998 | 0.9180 | 0.9245 | 0.9225 |
| PROMISE | lucene-2.4 | 0.6555 | 0.7062 | 0.5730 | 0.7307 | 0.6989 |
| PROMISE | poi-2.0 | 0.1520 | 0.2274 | 0.1557 | 0.4043 | 0.3280 |
| PROMISE | poi-3.0 | 0.8226 | 0.8634 | 0.5232 | 0.8476 | 0.8156 |
| PROMISE | prop-6 | 0.1737 | 0.1792 | 0.1519 | 0.2076 | 0.2285 |
| PROMISE | synapse-1.2 | 0.6152 | 0.5123 | 0.2999 | 0.5549 | 0.6398 |
| PROMISE | tomcat | 0.1373 | 0.2007 | 0.2120 | 0.2488 | 0.3455 |
| PROMISE | velocity-1.4 | 0.8492 | 0.8554 | 0.7647 | 0.8453 | 0.8555 |
| PROMISE | velocity-1.6 | 0.4602 | 0.4739 | 0.4322 | 0.5101 | 0.5422 |
| PROMISE | xalan-2.4 | 0.2585 | 0.2855 | 0.1657 | 0.3356 | 0.4129 |
| PROMISE | xerces-1.2 | 0.1153 | 0.1661 | 0.1565 | 0.2795 | 0.2991 |
| JIRA | activemq-5.0.0 | 0.4414 | 0.3904 | 0.2687 | 0.4317 | 0.4748 |
| JIRA | derby-10.5.1.1 | 0.3253 | 0.3440 | 0.2239 | 0.3525 | 0.3906 |
| JIRA | groovy-1_6_BETA_1 | 0.2390 | 0.2096 | 0.1923 | 0.3653 | 0.3172 |
| JIRA | hbase-0.94.0 | 0.3650 | 0.4491 | 0.3417 | 0.5408 | 0.4484 |
| JIRA | hive-0.9.0 | 0.3463 | 0.4507 | 0.4522 | 0.5102 | 0.5248 |
| DVG | activemq-5.1.0 | 0.1083 | 0.2082 | 0.2013 | 0.2429 | 0.3079 |
| DVG | activemq-5.2.0 | 0.2961 | 0.3247 | 0.0155 | 0.3624 | 0.3246 |
| DVG | activemq-5.3.0 | 0.3514 | 0.2625 | 0.0078 | 0.2204 | 0.3790 |
| DVG | camel-1.4.0 | 0.3696 | 0.3690 | 0.3647 | 0.3659 | 0.3747 |
| DVG | groovy-1.6Beta2 | 0.1831 | 0.1823 | 0.1832 | 0.3320 | 0.3019 |
| DVG | jruby-1.1 | 0.2673 | 0.3438 | 0.3766 | 0.5341 | 0.5412 |
| DVG | jruby-1.4.0 | 0.4720 | 0.4696 | 0.4434 | 0.4524 | 0.5005 |
| DVG | lucene-2.3.0 | 0.6256 | 0.5452 | 0.3519 | 0.6907 | 0.4982 |
| DVG | lucene-2.9.0 | 0.3630 | 0.3582 | 0.3693 | 0.4013 | 0.3809 |
| Average | Average | 0.3349 | 0.3533 | 0.2943 | 0.4094 | 0.4384 |
| Median | Median | 0.2979 | 0.2964 | 0.2497 | 0.3400 | 0.3881 |
| Improve (%) | Improve (%) | +30.92% | +24.08% | +48.96% | +7.09% | - |
| Win/tie/lose | Win/tie/lose | 26/3/0 | 26/3/0 | 25/4/0 | 16/8/5 | - |

### Table S6. Recall by target project version

[Download Table S6 as CSV](tables/table_s06.csv)

| Dataset | Project / Version | FD-HDP | MSMDA | KSETE | SMOTUNED | SAIR-HDP |
| --- | --- | --- | --- | --- | --- | --- |
| AEEEM | EQ | 0.4840 | 0.5353 | 0.5256 | 0.7917 | 0.7179 |
| AEEEM | JDT | 0.6444 | 0.6768 | 0.4606 | 0.6707 | 0.6020 |
| AEEEM | Lucene | 0.5621 | 0.6928 | 0.6863 | 0.3922 | 0.3922 |
| AEEEM | Mylyn | 0.5867 | 0.5357 | 0.5051 | 0.7636 | 0.4558 |
| AEEEM | PDE | 0.7924 | 0.6248 | 0.5170 | 0.5948 | 0.4830 |
| NASA | cm1 | 0.7059 | 0.5490 | 0.4412 | 0.2745 | 0.3431 |
| NASA | KC1 | 0.6564 | 0.6359 | 0.5282 | 0.6949 | 0.5013 |
| NASA | mw1 | 0.7424 | 0.6970 | 0.5909 | 0.3333 | 0.5000 |
| NASA | PC1 | 0.2688 | 0.6667 | 0.3763 | 0.4892 | 0.5753 |
| NASA | PC3 | 0.6417 | 0.7632 | 0.5296 | 0.6604 | 0.4922 |
| NASA | PC4 | 0.4859 | 0.7066 | 0.5235 | 0.7864 | 0.6291 |
| PROMISE | ant-1.3 | 0.9792 | 0.7083 | 0.6250 | 0.4583 | 0.7083 |
| PROMISE | camel-1.6 | 0.6889 | 0.5533 | 0.4489 | 0.5289 | 0.4333 |
| PROMISE | ivy-2.0 | 0.4375 | 0.7083 | 0.0000 | 0.5521 | 0.5833 |
| PROMISE | jedit-4.1 | 0.3968 | 0.6402 | 0.6085 | 0.6931 | 0.7513 |
| PROMISE | log4j-1.2 | 0.4150 | 0.5740 | 0.9647 | 1.0000 | 0.9978 |
| PROMISE | lucene-2.4 | 0.7778 | 0.6008 | 0.8724 | 0.7428 | 0.7963 |
| PROMISE | poi-2.0 | 0.7778 | 0.7222 | 0.4111 | 0.4444 | 0.5111 |
| PROMISE | poi-3.0 | 0.7467 | 0.7304 | 0.5333 | 0.8341 | 0.8681 |
| PROMISE | prop-6 | 0.4843 | 0.7547 | 0.6667 | 0.3019 | 0.2704 |
| PROMISE | synapse-1.2 | 0.3333 | 0.6763 | 0.5990 | 0.6860 | 0.6957 |
| PROMISE | tomcat | 0.6559 | 0.7849 | 0.6720 | 0.3495 | 0.4301 |
| PROMISE | velocity-1.4 | 0.9068 | 0.6497 | 0.9661 | 0.9520 | 0.9350 |
| PROMISE | velocity-1.6 | 0.6032 | 0.6667 | 0.3862 | 0.6931 | 0.6402 |
| PROMISE | xalan-2.4 | 0.4886 | 0.7197 | 0.8939 | 0.5152 | 0.4735 |
| PROMISE | xerces-1.2 | 0.5088 | 0.3860 | 0.6140 | 0.3743 | 0.3450 |
| JIRA | activemq-5.0.0 | 0.6071 | 0.8085 | 0.9092 | 0.8241 | 0.5801 |
| JIRA | derby-10.5.1.1 | 0.4771 | 0.7233 | 0.7614 | 0.6471 | 0.4837 |
| JIRA | groovy-1_6_BETA_1 | 0.5298 | 0.7738 | 0.4107 | 0.5179 | 0.5179 |
| JIRA | hbase-0.94.0 | 0.5581 | 0.7371 | 0.3067 | 0.6743 | 0.5352 |
| JIRA | hive-0.9.0 | 0.5737 | 0.7035 | 0.2714 | 0.7301 | 0.6593 |
| DVG | activemq-5.1.0 | 0.6938 | 0.8184 | 0.5854 | 0.5583 | 0.3957 |
| DVG | activemq-5.2.0 | 0.6514 | 0.7943 | 0.0362 | 0.7600 | 0.4743 |
| DVG | activemq-5.3.0 | 0.4434 | 0.7508 | 0.0129 | 0.7961 | 0.4175 |
| DVG | camel-1.4.0 | 0.2865 | 0.6754 | 0.4693 | 0.7222 | 0.4839 |
| DVG | groovy-1.6Beta2 | 0.4973 | 0.7760 | 0.3934 | 0.5464 | 0.3169 |
| DVG | jruby-1.1 | 0.5762 | 0.7952 | 0.6667 | 0.6667 | 0.6667 |
| DVG | jruby-1.4.0 | 0.4653 | 0.6852 | 0.5347 | 0.6921 | 0.6296 |
| DVG | lucene-2.3.0 | 0.5393 | 0.8981 | 0.6285 | 0.8662 | 0.5669 |
| DVG | lucene-2.9.0 | 0.3440 | 0.6636 | 0.4079 | 0.6606 | 0.5342 |
| Average | Average | 0.5693 | 0.6734 | 0.5388 | 0.6117 | 0.5612 |
| Median | Median | 0.5558 | 0.7035 | 0.5282 | 0.6604 | 0.5352 |
| Improve (%) | Improve (%) | -1.43% | -16.66% | +4.15% | -8.26% | - |
| Win/tie/lose | Win/tie/lose | 10/3/16 | 4/2/23 | 15/2/12 | 8/2/19 | - |

### Table S7. Pf by target project version

[Download Table S7 as CSV](tables/table_s07.csv)

| Dataset | Project / Version | FD-HDP | MSMDA | KSETE | SMOTUNED | SAIR-HDP |
| --- | --- | --- | --- | --- | --- | --- |
| AEEEM | EQ | 0.1474 | 0.3953 | 0.5513 | 0.3312 | 0.1987 |
| AEEEM | JDT | 0.3112 | 0.1969 | 0.0927 | 0.1501 | 0.1211 |
| AEEEM | Lucene | 0.2404 | 0.2590 | 0.2550 | 0.1182 | 0.0697 |
| AEEEM | Mylyn | 0.3382 | 0.2998 | 0.2251 | 0.3416 | 0.1090 |
| AEEEM | PDE | 0.5988 | 0.2564 | 0.2515 | 0.2606 | 0.1374 |
| NASA | cm1 | 0.5643 | 0.2909 | 0.2646 | 0.1579 | 0.1842 |
| NASA | KC1 | 0.3176 | 0.2097 | 0.1669 | 0.3392 | 0.1584 |
| NASA | mw1 | 0.5709 | 0.3278 | 0.3057 | 0.1087 | 0.1492 |
| NASA | PC1 | 0.1336 | 0.3019 | 0.1416 | 0.1122 | 0.0876 |
| NASA | PC3 | 0.5117 | 0.3095 | 0.2751 | 0.2313 | 0.1457 |
| NASA | PC4 | 0.2293 | 0.3050 | 0.3808 | 0.2104 | 0.1226 |
| PROMISE | ant-1.3 | 0.8889 | 0.4325 | 0.5873 | 0.1349 | 0.2659 |
| PROMISE | camel-1.6 | 0.5616 | 0.3735 | 0.3258 | 0.2937 | 0.2020 |
| PROMISE | ivy-2.0 | 0.2587 | 0.3107 | 0.0027 | 0.1400 | 0.1373 |
| PROMISE | jedit-4.1 | 0.1943 | 0.2763 | 0.3102 | 0.2299 | 0.2478 |
| PROMISE | log4j-1.2 | 0.4872 | 0.7436 | 1.0000 | 0.9487 | 0.9744 |
| PROMISE | lucene-2.4 | 0.6364 | 0.3697 | 0.9576 | 0.4030 | 0.5061 |
| PROMISE | poi-2.0 | 0.7192 | 0.3408 | 0.3003 | 0.0946 | 0.1502 |
| PROMISE | poi-3.0 | 0.2817 | 0.2016 | 0.8475 | 0.2636 | 0.3463 |
| PROMISE | prop-6 | 0.3242 | 0.3874 | 0.4147 | 0.1284 | 0.1018 |
| PROMISE | synapse-1.2 | 0.1338 | 0.3084 | 0.6417 | 0.2608 | 0.1837 |
| PROMISE | tomcat | 0.4075 | 0.3141 | 0.2501 | 0.1040 | 0.0805 |
| PROMISE | velocity-1.4 | 0.5043 | 0.3333 | 0.9060 | 0.5299 | 0.4786 |
| PROMISE | velocity-1.6 | 0.3691 | 0.3857 | 0.2672 | 0.3554 | 0.2893 |
| PROMISE | xalan-2.4 | 0.3007 | 0.3238 | 0.8079 | 0.1833 | 0.1195 |
| PROMISE | xerces-1.2 | 0.4678 | 0.3684 | 0.6429 | 0.1876 | 0.1548 |
| JIRA | activemq-5.0.0 | 0.1487 | 0.2330 | 0.4580 | 0.2142 | 0.1197 |
| JIRA | derby-10.5.1.1 | 0.1726 | 0.2273 | 0.4345 | 0.2027 | 0.1247 |
| JIRA | groovy-1_6_BETA_1 | 0.2063 | 0.2806 | 0.1608 | 0.0837 | 0.1098 |
| JIRA | hbase-0.94.0 | 0.3462 | 0.2353 | 0.1555 | 0.1540 | 0.1704 |
| JIRA | hive-0.9.0 | 0.3377 | 0.2157 | 0.0823 | 0.2047 | 0.1492 |
| DVG | activemq-5.1.0 | 0.5290 | 0.2638 | 0.1991 | 0.1590 | 0.0755 |
| DVG | activemq-5.2.0 | 0.3555 | 0.1984 | 0.2487 | 0.1695 | 0.1187 |
| DVG | activemq-5.3.0 | 0.1203 | 0.2577 | 0.0660 | 0.3495 | 0.0839 |
| DVG | camel-1.4.0 | 0.1186 | 0.2676 | 0.1900 | 0.2967 | 0.1880 |
| DVG | groovy-1.6Beta2 | 0.3076 | 0.3344 | 0.1654 | 0.1030 | 0.0685 |
| DVG | jruby-1.1 | 0.2278 | 0.2142 | 0.1502 | 0.0803 | 0.0783 |
| DVG | jruby-1.4.0 | 0.1189 | 0.1768 | 0.1513 | 0.1972 | 0.1440 |
| DVG | lucene-2.3.0 | 0.1376 | 0.2416 | 0.3901 | 0.1253 | 0.1855 |
| DVG | lucene-2.9.0 | 0.1644 | 0.2972 | 0.1739 | 0.2660 | 0.2192 |
| Average | Average | 0.3563 | 0.3111 | 0.3588 | 0.2318 | 0.1895 |
| Median | Median | 0.3242 | 0.3050 | 0.2751 | 0.2027 | 0.1492 |
| Improve (%) | Improve (%) | +46.81% | +39.08% | +47.18% | +18.25% | - |
| Win/tie/lose | Win/tie/lose | 25/0/4 | 27/0/2 | 24/2/3 | 19/5/5 | - |

### Table S8. AUC by target project version

[Download Table S8 as CSV](tables/table_s08.csv)

| Dataset | Project / Version | ARRAY | MBL-CPDP | FLR | SAIR-HDP |
| --- | --- | --- | --- | --- | --- |
| AEEEM | EQ | 0.7264 | 0.6456 | 0.6885 | 0.8412 |
| AEEEM | JDT | 0.8179 | 0.7337 | 0.7712 | 0.8251 |
| AEEEM | Lucene | 0.7713 | 0.7384 | 0.7538 | 0.7647 |
| AEEEM | Mylyn | 0.6346 | 0.6413 | 0.5946 | 0.7783 |
| AEEEM | PDE | 0.7341 | 0.5975 | 0.7193 | 0.7682 |
| NASA | cm1 | 0.6620 | 0.6020 | 0.6385 | 0.6870 |
| NASA | mw1 | 0.7248 | 0.5507 | 0.4753 | 0.7168 |
| NASA | PC3 | 0.7617 | 0.7064 | 0.6341 | 0.8084 |
| NASA | PC4 | 0.6482 | 0.7337 | 0.7513 | 0.8696 |
| PROMISE | ant-1.3 | 0.8564 | 0.6566 | 0.8316 | 0.7641 |
| PROMISE | camel-1.6 | 0.6207 | 0.5359 | 0.5900 | 0.6798 |
| PROMISE | ivy-2.0 | 0.8092 | 0.6308 | 0.7944 | 0.8034 |
| PROMISE | jedit-4.1 | 0.7948 | 0.6911 | 0.8343 | 0.8317 |
| PROMISE | log4j-1.2 | 0.6656 | 0.5280 | 0.6184 | 0.6140 |
| PROMISE | lucene-2.4 | 0.6672 | 0.5981 | 0.7027 | 0.7377 |
| PROMISE | poi-2.0 | 0.7039 | 0.5414 | 0.6590 | 0.7680 |
| PROMISE | poi-3.0 | 0.7828 | 0.7099 | 0.7766 | 0.8737 |
| PROMISE | prop-6 | 0.7006 | 0.6090 | 0.6688 | 0.6775 |
| PROMISE | tomcat | 0.8168 | 0.6952 | 0.8172 | 0.8048 |
| PROMISE | velocity-1.4 | 0.5370 | 0.5955 | 0.3525 | 0.8008 |
| PROMISE | velocity-1.6 | 0.7280 | 0.6551 | 0.6635 | 0.7329 |
| PROMISE | xalan-2.4 | 0.8067 | 0.5531 | 0.7595 | 0.7919 |
| PROMISE | xerces-1.2 | 0.5572 | 0.5343 | 0.4903 | 0.6841 |
| JIRA | activemq-5.0.0 | 0.8110 | 0.7724 | 0.8362 | 0.8438 |
| JIRA | derby-10.5.1.1 | 0.7887 | 0.7688 | 0.7857 | 0.7769 |
| JIRA | groovy-1_6_BETA_1 | 0.7270 | 0.6871 | 0.7896 | 0.7957 |
| JIRA | hbase-0.94.0 | 0.7665 | 0.8050 | 0.8173 | 0.7762 |
| JIRA | hive-0.9.0 | 0.8258 | 0.7562 | 0.7743 | 0.8475 |
| DVG | activemq-5.1.0 | 0.8212 | 0.6430 | 0.8420 | 0.8026 |
| DVG | activemq-5.2.0 | 0.7615 | 0.7316 | 0.8681 | 0.8040 |
| DVG | activemq-5.3.0 | 0.7718 | 0.7202 | 0.8169 | 0.7916 |
| DVG | camel-1.4.0 | 0.7574 | 0.7109 | 0.8005 | 0.7238 |
| DVG | groovy-1.6Beta2 | 0.6884 | 0.6889 | 0.7544 | 0.7940 |
| DVG | jruby-1.1 | 0.8823 | 0.8761 | 0.8952 | 0.8788 |
| DVG | jruby-1.4.0 | 0.8271 | 0.8234 | 0.8246 | 0.8373 |
| DVG | lucene-2.3.0 | 0.6492 | 0.8458 | 0.8676 | 0.7679 |
| DVG | lucene-2.9.0 | 0.7201 | 0.5896 | 0.7696 | 0.7304 |
| Average | Average | 0.7392 | 0.6639 | 0.7166 | 0.7758 |
| Median | Median | 0.7387 | 0.6511 | 0.7554 | 0.7851 |
| Improve (%) | Improve (%) | +4.95% | +16.85% | +8.25% | - |
| Win/tie/lose | Win/tie/lose | 13/10/3 | 23/2/1 | 14/8/4 | - |

### Table S9. G-Mean by target project version

[Download Table S9 as CSV](tables/table_s09.csv)

| Dataset | Project / Version | ARRAY | MBL-CPDP | FLR | SAIR-HDP |
| --- | --- | --- | --- | --- | --- |
| AEEEM | EQ | 0.6337 | 0.3985 | 0.4304 | 0.7577 |
| AEEEM | JDT | 0.7426 | 0.6606 | 0.5809 | 0.7273 |
| AEEEM | Lucene | 0.6745 | 0.6495 | 0.5281 | 0.6033 |
| AEEEM | Mylyn | 0.6222 | 0.6116 | 0.4183 | 0.6373 |
| AEEEM | PDE | 0.6597 | 0.6064 | 0.4886 | 0.6443 |
| NASA | cm1 | 0.6155 | 0.4769 | 0.0000 | 0.5277 |
| NASA | mw1 | 0.6813 | 0.3149 | 0.0000 | 0.6485 |
| NASA | PC3 | 0.6588 | 0.6456 | 0.0644 | 0.6477 |
| NASA | PC4 | 0.5325 | 0.4466 | 0.4029 | 0.7390 |
| PROMISE | ant-1.3 | 0.6356 | 0.6025 | 0.6969 | 0.7175 |
| PROMISE | camel-1.6 | 0.6005 | 0.4580 | 0.2765 | 0.5825 |
| PROMISE | ivy-2.0 | 0.6557 | 0.5041 | 0.6558 | 0.7071 |
| PROMISE | jedit-4.1 | 0.6998 | 0.6212 | 0.2394 | 0.7515 |
| PROMISE | log4j-1.2 | 0.4854 | 0.3304 | 0.2439 | 0.0925 |
| PROMISE | lucene-2.4 | 0.5730 | 0.5028 | 0.1625 | 0.6266 |
| PROMISE | poi-2.0 | 0.6288 | 0.3138 | 0.3470 | 0.6538 |
| PROMISE | poi-3.0 | 0.6683 | 0.6902 | 0.1840 | 0.7514 |
| PROMISE | prop-6 | 0.6204 | 0.5064 | 0.5816 | 0.4903 |
| PROMISE | tomcat | 0.7079 | 0.6191 | 0.5628 | 0.6259 |
| PROMISE | velocity-1.4 | 0.4508 | 0.5899 | 0.1743 | 0.6973 |
| PROMISE | velocity-1.6 | 0.5820 | 0.4919 | 0.2688 | 0.6726 |
| PROMISE | xalan-2.4 | 0.6936 | 0.4335 | 0.3631 | 0.6398 |
| PROMISE | xerces-1.2 | 0.5302 | 0.5208 | 0.3972 | 0.5380 |
| JIRA | activemq-5.0.0 | 0.6595 | 0.7607 | 0.6812 | 0.7144 |
| JIRA | derby-10.5.1.1 | 0.7051 | 0.7144 | 0.3224 | 0.6502 |
| JIRA | groovy-1_6_BETA_1 | 0.6545 | 0.5652 | 0.5088 | 0.6742 |
| JIRA | hbase-0.94.0 | 0.6814 | 0.6980 | 0.5157 | 0.6638 |
| JIRA | hive-0.9.0 | 0.7067 | 0.7313 | 0.3989 | 0.7489 |
| DVG | activemq-5.1.0 | 0.6721 | 0.5423 | 0.5530 | 0.6043 |
| DVG | activemq-5.2.0 | 0.6123 | 0.6467 | 0.5686 | 0.6445 |
| DVG | activemq-5.3.0 | 0.6147 | 0.6577 | 0.4777 | 0.6181 |
| DVG | camel-1.4.0 | 0.4422 | 0.6391 | 0.5788 | 0.6266 |
| DVG | groovy-1.6Beta2 | 0.5959 | 0.6409 | 0.3417 | 0.5405 |
| DVG | jruby-1.1 | 0.8061 | 0.7314 | 0.7346 | 0.7837 |
| DVG | jruby-1.4.0 | 0.7386 | 0.6591 | 0.4945 | 0.7331 |
| DVG | lucene-2.3.0 | 0.4737 | 0.4240 | 0.6473 | 0.6777 |
| DVG | lucene-2.9.0 | 0.5141 | 0.4903 | 0.5134 | 0.6442 |
| Average | Average | 0.6366 | 0.5577 | 0.3981 | 0.6383 |
| Median | Median | 0.6441 | 0.5755 | 0.4218 | 0.6481 |
| Improve (%) | Improve (%) | +0.27% | +14.44% | +60.33% | - |
| Win/tie/lose | Win/tie/lose | 10/9/7 | 16/7/3 | 24/0/2 | - |

### Table S10. F1 by target project version

[Download Table S10 as CSV](tables/table_s10.csv)

| Dataset | Project / Version | ARRAY | MBL-CPDP | FLR | SAIR-HDP |
| --- | --- | --- | --- | --- | --- |
| AEEEM | EQ | 0.5579 | 0.4527 | 0.3089 | 0.7119 |
| AEEEM | JDT | 0.5486 | 0.4756 | 0.4817 | 0.5827 |
| AEEEM | Lucene | 0.3549 | 0.3408 | 0.3270 | 0.3780 |
| AEEEM | Mylyn | 0.3421 | 0.3266 | 0.2454 | 0.4192 |
| AEEEM | PDE | 0.3697 | 0.3051 | 0.3222 | 0.4142 |
| NASA | cm1 | 0.2988 | 0.2498 | 0.0000 | 0.2662 |
| NASA | mw1 | 0.3245 | 0.1224 | 0.0000 | 0.3651 |
| NASA | PC3 | 0.3337 | 0.3147 | 0.0123 | 0.3911 |
| NASA | PC4 | 0.2657 | 0.2307 | 0.2334 | 0.4967 |
| PROMISE | ant-1.3 | 0.3869 | 0.3590 | 0.4955 | 0.4557 |
| PROMISE | camel-1.6 | 0.3685 | 0.2553 | 0.1356 | 0.3770 |
| PROMISE | ivy-2.0 | 0.3007 | 0.2419 | 0.4030 | 0.4372 |
| PROMISE | jedit-4.1 | 0.5444 | 0.4740 | 0.1067 | 0.6044 |
| PROMISE | log4j-1.2 | 0.4131 | 0.7768 | 0.1125 | 0.9586 |
| PROMISE | lucene-2.4 | 0.5294 | 0.5554 | 0.0520 | 0.7443 |
| PROMISE | poi-2.0 | 0.2871 | 0.1388 | 0.2035 | 0.3906 |
| PROMISE | poi-3.0 | 0.6544 | 0.7532 | 0.0657 | 0.8402 |
| PROMISE | prop-6 | 0.2502 | 0.1952 | 0.2599 | 0.2470 |
| PROMISE | tomcat | 0.2891 | 0.2950 | 0.3639 | 0.3819 |
| PROMISE | velocity-1.4 | 0.3746 | 0.7248 | 0.0636 | 0.8934 |
| PROMISE | velocity-1.6 | 0.4707 | 0.5329 | 0.1325 | 0.5842 |
| PROMISE | xalan-2.4 | 0.4013 | 0.2502 | 0.2090 | 0.4361 |
| PROMISE | xerces-1.2 | 0.2651 | 0.2668 | 0.2243 | 0.3200 |
| JIRA | activemq-5.0.0 | 0.5088 | 0.5483 | 0.5798 | 0.5211 |
| JIRA | derby-10.5.1.1 | 0.4239 | 0.4381 | 0.1850 | 0.4314 |
| JIRA | groovy-1_6_BETA_1 | 0.3497 | 0.3174 | 0.3354 | 0.3850 |
| JIRA | hbase-0.94.0 | 0.4986 | 0.5386 | 0.3906 | 0.4859 |
| JIRA | hive-0.9.0 | 0.5695 | 0.5483 | 0.2678 | 0.5842 |
| DVG | activemq-5.1.0 | 0.3638 | 0.2849 | 0.3858 | 0.3457 |
| DVG | activemq-5.2.0 | 0.3652 | 0.4196 | 0.4715 | 0.3836 |
| DVG | activemq-5.3.0 | 0.3698 | 0.3704 | 0.3458 | 0.3965 |
| DVG | camel-1.4.0 | 0.3078 | 0.4354 | 0.4692 | 0.4218 |
| DVG | groovy-1.6Beta2 | 0.3029 | 0.2854 | 0.1743 | 0.3085 |
| DVG | jruby-1.1 | 0.5267 | 0.5231 | 0.5781 | 0.5958 |
| DVG | jruby-1.4.0 | 0.5757 | 0.4639 | 0.3807 | 0.5552 |
| DVG | lucene-2.3.0 | 0.3137 | 0.3444 | 0.5616 | 0.5277 |
| DVG | lucene-2.9.0 | 0.3366 | 0.3110 | 0.3667 | 0.4425 |
| Average | Average | 0.3953 | 0.3796 | 0.2563 | 0.4846 |
| Median | Median | 0.3853 | 0.3521 | 0.2574 | 0.4366 |
| Improve (%) | Improve (%) | +22.59% | +27.66% | +89.08% | - |
| Win/tie/lose | Win/tie/lose | 20/5/1 | 22/3/1 | 22/2/2 | - |

### Table S11. Precision by target project version

[Download Table S11 as CSV](tables/table_s11.csv)

| Dataset | Project / Version | ARRAY | MBL-CPDP | FLR | SAIR-HDP |
| --- | --- | --- | --- | --- | --- |
| AEEEM | EQ | 0.7207 | 0.5733 | 0.7877 | 0.7083 |
| AEEEM | JDT | 0.4412 | 0.4065 | 0.7956 | 0.5652 |
| AEEEM | Lucene | 0.2653 | 0.2660 | 0.3688 | 0.3700 |
| AEEEM | Mylyn | 0.2633 | 0.2475 | 0.3699 | 0.3881 |
| AEEEM | PDE | 0.2704 | 0.2083 | 0.4482 | 0.3661 |
| NASA | cm1 | 0.2027 | 0.2490 | 0.0000 | 0.2180 |
| NASA | mw1 | 0.2160 | 0.0908 | 0.0000 | 0.2893 |
| NASA | PC3 | 0.2291 | 0.2027 | 0.5000 | 0.3269 |
| NASA | PC4 | 0.2169 | 0.1577 | 0.3771 | 0.4151 |
| PROMISE | ant-1.3 | 0.2411 | 0.2957 | 0.4434 | 0.3386 |
| PROMISE | camel-1.6 | 0.2695 | 0.2355 | 0.5338 | 0.3400 |
| PROMISE | ivy-2.0 | 0.1807 | 0.2038 | 0.3426 | 0.3516 |
| PROMISE | jedit-4.1 | 0.4062 | 0.4868 | 0.6444 | 0.5061 |
| PROMISE | log4j-1.2 | 0.9674 | 0.9177 | 1.0000 | 0.9225 |
| PROMISE | lucene-2.4 | 0.7557 | 0.6143 | 1.0000 | 0.6989 |
| PROMISE | poi-2.0 | 0.1857 | 0.1193 | 0.6333 | 0.3280 |
| PROMISE | poi-3.0 | 0.8544 | 0.7977 | 0.9213 | 0.8156 |
| PROMISE | prop-6 | 0.1473 | 0.1254 | 0.1867 | 0.2285 |
| PROMISE | tomcat | 0.1772 | 0.2209 | 0.4012 | 0.3455 |
| PROMISE | velocity-1.4 | 0.8205 | 0.8079 | 0.5185 | 0.8555 |
| PROMISE | velocity-1.6 | 0.5577 | 0.4063 | 0.6389 | 0.5422 |
| PROMISE | xalan-2.4 | 0.2569 | 0.3409 | 0.4486 | 0.4129 |
| PROMISE | xerces-1.2 | 0.1859 | 0.1878 | 0.3320 | 0.2991 |
| JIRA | activemq-5.0.0 | 0.5594 | 0.4633 | 0.7332 | 0.4748 |
| JIRA | derby-10.5.1.1 | 0.3152 | 0.3305 | 0.8063 | 0.3906 |
| JIRA | groovy-1_6_BETA_1 | 0.2728 | 0.3318 | 0.4500 | 0.3172 |
| JIRA | hbase-0.94.0 | 0.4423 | 0.5143 | 0.6673 | 0.4484 |
| JIRA | hive-0.9.0 | 0.5869 | 0.4729 | 0.8014 | 0.5248 |
| DVG | activemq-5.1.0 | 0.2838 | 0.2830 | 0.5002 | 0.3079 |
| DVG | activemq-5.2.0 | 0.3236 | 0.4295 | 0.8552 | 0.3246 |
| DVG | activemq-5.3.0 | 0.3290 | 0.2917 | 0.6841 | 0.3790 |
| DVG | camel-1.4.0 | 0.6649 | 0.4099 | 0.7329 | 0.3747 |
| DVG | groovy-1.6Beta2 | 0.2422 | 0.1992 | 0.3175 | 0.3019 |
| DVG | jruby-1.1 | 0.3999 | 0.4783 | 0.5850 | 0.5412 |
| DVG | jruby-1.4.0 | 0.5371 | 0.3372 | 0.8235 | 0.5005 |
| DVG | lucene-2.3.0 | 0.4080 | 0.4920 | 0.7922 | 0.4982 |
| DVG | lucene-2.9.0 | 0.3811 | 0.3341 | 0.5256 | 0.3809 |
| Average | Average | 0.3729 | 0.3495 | 0.5306 | 0.4370 |
| Median | Median | 0.2928 | 0.3266 | 0.5394 | 0.3894 |
| Improve (%) | Improve (%) | +17.19% | +25.03% | -17.63% | - |
| Win/tie/lose | Win/tie/lose | 18/5/3 | 21/3/2 | 5/2/19 | - |

### Table S12. Recall by target project version

[Download Table S12 as CSV](tables/table_s12.csv)

| Dataset | Project / Version | ARRAY | MBL-CPDP | FLR | SAIR-HDP |
| --- | --- | --- | --- | --- | --- |
| AEEEM | EQ | 0.4551 | 0.5224 | 0.1923 | 0.7179 |
| AEEEM | JDT | 0.7253 | 0.6242 | 0.3455 | 0.6020 |
| AEEEM | Lucene | 0.5359 | 0.5033 | 0.2941 | 0.3922 |
| AEEEM | Mylyn | 0.4881 | 0.5340 | 0.1837 | 0.4558 |
| AEEEM | PDE | 0.5848 | 0.5788 | 0.2515 | 0.4830 |
| NASA | cm1 | 0.5686 | 0.4020 | 0.0000 | 0.3431 |
| NASA | mw1 | 0.6515 | 0.2273 | 0.0000 | 0.5000 |
| NASA | PC3 | 0.6137 | 0.7259 | 0.0062 | 0.4922 |
| NASA | PC4 | 0.3427 | 0.4437 | 0.1690 | 0.6291 |
| PROMISE | ant-1.3 | 0.9792 | 0.5000 | 0.5625 | 0.7083 |
| PROMISE | camel-1.6 | 0.5822 | 0.3289 | 0.0778 | 0.4333 |
| PROMISE | ivy-2.0 | 0.8958 | 0.4375 | 0.4896 | 0.5833 |
| PROMISE | jedit-4.1 | 0.8254 | 0.4815 | 0.0582 | 0.7513 |
| PROMISE | log4j-1.2 | 0.2627 | 0.7263 | 0.0596 | 0.9978 |
| PROMISE | lucene-2.4 | 0.4074 | 0.5412 | 0.0267 | 0.7963 |
| PROMISE | poi-2.0 | 0.6333 | 0.2556 | 0.1222 | 0.5111 |
| PROMISE | poi-3.0 | 0.5304 | 0.7348 | 0.0341 | 0.8681 |
| PROMISE | prop-6 | 0.8302 | 0.5723 | 0.4277 | 0.2704 |
| PROMISE | tomcat | 0.7849 | 0.5161 | 0.3333 | 0.4301 |
| PROMISE | velocity-1.4 | 0.2429 | 0.6610 | 0.0339 | 0.9350 |
| PROMISE | velocity-1.6 | 0.4074 | 0.8042 | 0.0741 | 0.6402 |
| PROMISE | xalan-2.4 | 0.9167 | 0.2159 | 0.1364 | 0.4735 |
| PROMISE | xerces-1.2 | 0.4620 | 0.4912 | 0.1696 | 0.3450 |
| JIRA | activemq-5.0.0 | 0.4667 | 0.6950 | 0.4794 | 0.5801 |
| JIRA | derby-10.5.1.1 | 0.6471 | 0.6667 | 0.1046 | 0.4837 |
| JIRA | groovy-1_6_BETA_1 | 0.4881 | 0.5774 | 0.2679 | 0.5179 |
| JIRA | hbase-0.94.0 | 0.5714 | 0.5695 | 0.2762 | 0.5352 |
| JIRA | hive-0.9.0 | 0.5531 | 0.6578 | 0.1608 | 0.6593 |
| DVG | activemq-5.1.0 | 0.5068 | 0.3442 | 0.3144 | 0.3957 |
| DVG | activemq-5.2.0 | 0.4190 | 0.4705 | 0.3257 | 0.4743 |
| DVG | activemq-5.3.0 | 0.4223 | 0.5129 | 0.2314 | 0.4175 |
| DVG | camel-1.4.0 | 0.2003 | 0.5673 | 0.3450 | 0.4839 |
| DVG | groovy-1.6Beta2 | 0.4044 | 0.5301 | 0.1202 | 0.3169 |
| DVG | jruby-1.1 | 0.7714 | 0.6048 | 0.5714 | 0.6667 |
| DVG | jruby-1.4.0 | 0.6204 | 0.8148 | 0.2477 | 0.6296 |
| DVG | lucene-2.3.0 | 0.2548 | 0.3355 | 0.4352 | 0.5669 |
| DVG | lucene-2.9.0 | 0.3014 | 0.3440 | 0.2816 | 0.5342 |
| Average | Average | 0.5934 | 0.5296 | 0.2104 | 0.5578 |
| Median | Median | 0.5766 | 0.5193 | 0.1880 | 0.5176 |
| Improve (%) | Improve (%) | -6.00% | +5.32% | +165.08% | - |
| Win/tie/lose | Win/tie/lose | 8/1/17 | 11/2/13 | 25/0/1 | - |

### Table S13. Pf by target project version

[Download Table S13 as CSV](tables/table_s13.csv)

| Dataset | Project / Version | ARRAY | MBL-CPDP | FLR | SAIR-HDP |
| --- | --- | --- | --- | --- | --- |
| AEEEM | EQ | 0.1175 | 0.3932 | 0.0342 | 0.1987 |
| AEEEM | JDT | 0.2396 | 0.2717 | 0.0232 | 0.1211 |
| AEEEM | Lucene | 0.1507 | 0.1541 | 0.0511 | 0.0697 |
| AEEEM | Mylyn | 0.2069 | 0.2499 | 0.0474 | 0.1090 |
| AEEEM | PDE | 0.2557 | 0.3553 | 0.0501 | 0.1374 |
| NASA | cm1 | 0.3333 | 0.2544 | 0.0175 | 0.1842 |
| NASA | mw1 | 0.2873 | 0.2155 | 0.0147 | 0.1492 |
| NASA | PC3 | 0.2927 | 0.3960 | 0.0009 | 0.1457 |
| NASA | PC4 | 0.1714 | 0.1841 | 0.0387 | 0.1226 |
| PROMISE | ant-1.3 | 0.5873 | 0.2500 | 0.1349 | 0.2659 |
| PROMISE | camel-1.6 | 0.3805 | 0.2320 | 0.0166 | 0.2020 |
| PROMISE | ivy-2.0 | 0.5200 | 0.2613 | 0.1200 | 0.1373 |
| PROMISE | jedit-4.1 | 0.4064 | 0.1836 | 0.0107 | 0.2478 |
| PROMISE | log4j-1.2 | 0.1026 | 0.6923 | 0.0000 | 0.9744 |
| PROMISE | lucene-2.4 | 0.1939 | 0.4636 | 0.0000 | 0.5061 |
| PROMISE | poi-2.0 | 0.3754 | 0.1922 | 0.0105 | 0.1502 |
| PROMISE | poi-3.0 | 0.1576 | 0.3282 | 0.0052 | 0.3463 |
| PROMISE | prop-6 | 0.5361 | 0.4632 | 0.2077 | 0.1018 |
| PROMISE | tomcat | 0.3616 | 0.1909 | 0.0496 | 0.0805 |
| PROMISE | velocity-1.4 | 0.1624 | 0.4701 | 0.0940 | 0.4786 |
| PROMISE | velocity-1.6 | 0.1680 | 0.6364 | 0.0220 | 0.2893 |
| PROMISE | xalan-2.4 | 0.4752 | 0.0781 | 0.0299 | 0.1195 |
| PROMISE | xerces-1.2 | 0.3910 | 0.4226 | 0.0655 | 0.1548 |
| JIRA | activemq-5.0.0 | 0.0678 | 0.1629 | 0.0322 | 0.1197 |
| JIRA | derby-10.5.1.1 | 0.2316 | 0.2298 | 0.0041 | 0.1247 |
| JIRA | groovy-1_6_BETA_1 | 0.1220 | 0.2917 | 0.0305 | 0.1098 |
| JIRA | hbase-0.94.0 | 0.1872 | 0.1441 | 0.0357 | 0.1704 |
| JIRA | hive-0.9.0 | 0.0970 | 0.1841 | 0.0099 | 0.1492 |
| DVG | activemq-5.1.0 | 0.1083 | 0.0782 | 0.0266 | 0.0755 |
| DVG | activemq-5.2.0 | 0.1052 | 0.1002 | 0.0066 | 0.1187 |
| DVG | activemq-5.3.0 | 0.1053 | 0.1556 | 0.0130 | 0.0839 |
| DVG | camel-1.4.0 | 0.0234 | 0.2239 | 0.0291 | 0.1880 |
| DVG | groovy-1.6Beta2 | 0.1190 | 0.2133 | 0.0242 | 0.0685 |
| DVG | jruby-1.1 | 0.1573 | 0.0887 | 0.0550 | 0.0783 |
| DVG | jruby-1.4.0 | 0.1205 | 0.4199 | 0.0120 | 0.1440 |
| DVG | lucene-2.3.0 | 0.1191 | 0.0534 | 0.0370 | 0.1855 |
| DVG | lucene-2.9.0 | 0.1221 | 0.1591 | 0.0635 | 0.2192 |
| Average | Average | 0.2668 | 0.2808 | 0.0424 | 0.1949 |
| Median | Median | 0.2356 | 0.2513 | 0.0317 | 0.1474 |
| Improve (%) | Improve (%) | +26.97% | +30.60% | -359.75% | - |
| Win/tie/lose | Win/tie/lose | 17/4/5 | 19/2/5 | 1/1/24 | - |

## S2 Paired descriptive comparisons

### Table S14. Baseline contrasts

[Download Table S14 as CSV](tables/table_s14.csv)

| Reference | Metric | Systems | Mean delta | Median delta | Win/tie/lose |
| --- | --- | --- | --- | --- | --- |
| FD-HDP | AUC | 29 | 0.0914 | 0.0774 | 29/0/0 |
| FD-HDP | G-Mean | 29 | 0.1179 | 0.1192 | 26/2/1 |
| FD-HDP | F1 | 29 | 0.1332 | 0.1210 | 28/1/0 |
| FD-HDP | Precision | 29 | 0.1035 | 0.0845 | 26/3/0 |
| FD-HDP | Recall | 29 | -0.0082 | -0.0291 | 10/3/16 |
| FD-HDP | Pf | 29 | -0.1668 | -0.1758 | 25/0/4 |
| MSMDA | AUC | 29 | 0.0387 | 0.0205 | 15/8/6 |
| MSMDA | G-Mean | 29 | -0.0300 | -0.0357 | 9/4/16 |
| MSMDA | F1 | 29 | 0.0522 | 0.0474 | 20/4/5 |
| MSMDA | Precision | 29 | 0.0851 | 0.0831 | 26/3/0 |
| MSMDA | Recall | 29 | -0.1122 | -0.1250 | 4/2/23 |
| MSMDA | Pf | 29 | -0.1216 | -0.1255 | 27/0/2 |
| KSETE | AUC | 29 | 0.1542 | 0.1224 | 28/1/0 |
| KSETE | G-Mean | 29 | 0.1347 | 0.0925 | 22/4/3 |
| KSETE | F1 | 29 | 0.1322 | 0.0909 | 25/4/0 |
| KSETE | Precision | 29 | 0.1441 | 0.1164 | 25/4/0 |
| KSETE | Recall | 29 | 0.0223 | 0.0331 | 15/2/12 |
| KSETE | Pf | 29 | -0.1693 | -0.1294 | 24/2/3 |
| SMOTUNED | AUC | 29 | 0.0024 | 0.0008 | 9/14/6 |
| SMOTUNED | G-Mean | 29 | -0.0101 | -0.0123 | 9/9/11 |
| SMOTUNED | F1 | 29 | 0.0093 | 0.0111 | 14/10/5 |
| SMOTUNED | Precision | 29 | 0.0290 | 0.0210 | 16/8/5 |
| SMOTUNED | Recall | 29 | -0.0506 | -0.0417 | 8/2/19 |
| SMOTUNED | Pf | 29 | -0.0423 | -0.0290 | 19/5/5 |
| ARRAY | AUC | 26 | 0.0366 | 0.0204 | 13/10/3 |
| ARRAY | G-Mean | 26 | 0.0017 | -0.0027 | 10/9/7 |
| ARRAY | F1 | 26 | 0.0893 | 0.0562 | 20/5/1 |
| ARRAY | Precision | 26 | 0.0641 | 0.0744 | 18/5/3 |
| ARRAY | Recall | 26 | -0.0356 | -0.0609 | 8/1/17 |
| ARRAY | Pf | 26 | -0.0719 | -0.1024 | 17/4/5 |
| MBL-CPDP | AUC | 26 | 0.1119 | 0.1072 | 23/2/1 |
| MBL-CPDP | G-Mean | 26 | 0.0806 | 0.0534 | 16/7/3 |
| MBL-CPDP | F1 | 26 | 0.1050 | 0.0947 | 22/3/1 |
| MBL-CPDP | Precision | 26 | 0.0875 | 0.0974 | 21/3/2 |
| MBL-CPDP | Recall | 26 | 0.0282 | -0.0104 | 11/2/13 |
| MBL-CPDP | Pf | 26 | -0.0859 | -0.0877 | 19/2/5 |
| FLR | AUC | 26 | 0.0592 | 0.0276 | 14/8/4 |
| FLR | G-Mean | 26 | 0.2402 | 0.1795 | 24/0/2 |
| FLR | F1 | 26 | 0.2283 | 0.1850 | 22/2/2 |
| FLR | Precision | 26 | -0.0935 | -0.0807 | 5/2/19 |
| FLR | Recall | 26 | 0.3474 | 0.2925 | 25/0/1 |
| FLR | Pf | 26 | 0.1525 | 0.1258 | 1/1/24 |

### Table S15. RQ5 target-observation, ensemble and boundary contrasts

[Download Table S15 as CSV](tables/table_s15.csv)

| Control | Metric | N | Mean delta | 95% bootstrap interval |
| --- | --- | --- | --- | --- |
| No target head samples | AUC | 29 | 0.0498 | [+0.0286, +0.0740] |
| No target head samples | G-Mean | 29 | 0.0417 | [+0.0208, +0.0642] |
| No target head samples | F1 | 29 | 0.0373 | [+0.0182, +0.0568] |
| No target head samples | Precision | 29 | 0.0397 | [+0.0195, +0.0599] |
| No target head samples | Recall | 29 | 0.0315 | [+0.0090, +0.0553] |
| No target head samples | Pf | 29 | -0.0296 | [-0.0503, -0.0113] |
| No ensemble aggregation | AUC | 29 | 0.1186 | [+0.1054, +0.1320] |
| No ensemble aggregation | G-Mean | 29 | 0.1142 | [+0.0895, +0.1351] |
| No ensemble aggregation | F1 | 29 | 0.1151 | [+0.0997, +0.1296] |
| No ensemble aggregation | Precision | 29 | 0.0784 | [+0.0633, +0.0931] |
| No ensemble aggregation | Recall | 29 | 0.1572 | [+0.1308, +0.1820] |
| No ensemble aggregation | Pf | 29 | -0.0096 | [-0.0270, +0.0059] |
| Logistic boundary | AUC | 29 | 0.0736 | [+0.0507, +0.0997] |
| Logistic boundary | G-Mean | 29 | 0.0794 | [+0.0448, +0.1151] |
| Logistic boundary | F1 | 29 | 0.0642 | [+0.0421, +0.0875] |
| Logistic boundary | Precision | 29 | 0.0455 | [+0.0212, +0.0721] |
| Logistic boundary | Recall | 29 | 0.0494 | [+0.0134, +0.0854] |
| Logistic boundary | Pf | 29 | -0.0539 | [-0.1061, -0.0099] |

Mean and median deltas in Table S14 are SAIR-HDP minus the baseline; positive differences favor SAIR-HDP except for Pf. The median paired difference need not equal the difference between two medians. Win/tie/lose uses unrounded system means and the absolute 0.02 tie tolerance, including the boundary. It describes coverage beyond that tolerance, not statistical superiority. Table S15 reports mean differences for the three RQ5 controls and bootstrap intervals only. Intervals condition on the current source pool; related versions are not independent replicates. JIRA and DVG share upstream data. Figure 7 in the main text visualizes the three RQ5 contrasts on a common scale; the Pf difference is reversed so positive plotted values always favor SAIR-HDP. N denotes software systems.

## S3 Additional component evidence

The main RQ5 ensemble control removes averaging over 500 randomized trees, using the first constituent generated by the unchanged seed. It retains leaf size, feature sampling, bootstrap, observations, representation and sample weights. No individual-tree or seed search is performed. Whole-pipeline held-out calibration remains unchanged; sparse single-tree OOB diagnostic scores do not set the reported cutoff. All 120 target-seed fits preserve upstream anchor and source records and fold indices. No target head samples and Logistic boundary retain their original predictions and intervals. Tables S16 and S17 retain the earlier small-effect controls. Three representation controls were specified and completed before the ensemble run, and all outcomes appear below. These are exploratory component analyses on development-used data, not independently preregistered confirmation. The historical fixed-cutoff intervention is not used as the model-component replacement.

### Table S16. Original source classifier-row removal contrast

[Download Table S16 as CSV](tables/table_s16.csv)

| Control | Metric | N | Mean delta | 95% bootstrap interval |
| --- | --- | --- | --- | --- |
| No source head samples | AUC | 29 | 0.0010 | [-0.0034, +0.0051] |
| No source head samples | G-Mean | 29 | 0.0020 | [-0.0078, +0.0126] |
| No source head samples | F1 | 29 | -0.0010 | [-0.0092, +0.0071] |
| No source head samples | Precision | 29 | 0.0005 | [-0.0092, +0.0096] |
| No source head samples | Recall | 29 | -0.0036 | [-0.0156, +0.0087] |
| No source head samples | Pf | 29 | -0.0049 | [-0.0111, +0.0015] |

### Table S17. Uniform classifier-weight control

[Download Table S17 as CSV](tables/table_s17.csv)

| Method | AUC | G-Mean | F1 | Precision | Recall | Pf |
| --- | --- | --- | --- | --- | --- | --- |
| SAIR-HDP | 0.7797 | 0.6456 | 0.4867 | 0.4384 | 0.5612 | 0.1895 |
| Uniform classifier weights | 0.7724 | 0.6264 | 0.4732 | 0.4197 | 0.5555 | 0.2081 |

### Table S18. Representation-control system means

[Download Table S18 as CSV](tables/table_s18.csv)

| Method | AUC | G-Mean | F1 | Precision | Recall | Pf |
| --- | --- | --- | --- | --- | --- | --- |
| SAIR-HDP | 0.7797 | 0.6456 | 0.4867 | 0.4384 | 0.5612 | 0.1895 |
| No project-relative views | 0.7731 | 0.6390 | 0.4800 | 0.4256 | 0.5646 | 0.2034 |
| No magnitude views | 0.7806 | 0.6445 | 0.4868 | 0.4367 | 0.5638 | 0.1934 |
| Coverage-only anchors | 0.7835 | 0.6404 | 0.4857 | 0.4403 | 0.5535 | 0.1857 |

No project-relative views retains the same selected raw anchors but removes robust-standardized and percentile coordinates. No magnitude views retains only percentile coordinates on those anchors. Coverage-only anchors replaces defect-relevance ordering with compatibility-weighted coverage at the same anchor-count cap and stable lexical tie order, retaining source reliability and all views. Every control uses the same source pool policy, label budget, classifier and whole-pipeline calibration; selecting anchors by coverage intentionally changes anchor identities. Each control has 120 fits over the same 40 versions and 29 systems. No representation intervention reaches a 0.05 absolute system-macro difference on any reported metric. Coverage-only anchors gives slightly higher AUC than the full model, and percentile-only inputs have nearly identical AUC and F1. These outcomes constrain claims of necessity for the original representation components.

### Table S19. Representation-control paired differences

[Download Table S19 as CSV](tables/table_s19.csv)

| Control | Metric | N | Mean delta | 95% bootstrap interval |
| --- | --- | --- | --- | --- |
| No project-relative views | AUC | 29 | 0.0066 | [+0.0022, +0.0110] |
| No project-relative views | G-Mean | 29 | 0.0066 | [-0.0010, +0.0157] |
| No project-relative views | F1 | 29 | 0.0067 | [+0.0002, +0.0142] |
| No project-relative views | Precision | 29 | 0.0128 | [+0.0054, +0.0193] |
| No project-relative views | Recall | 29 | -0.0034 | [-0.0138, +0.0084] |
| No project-relative views | Pf | 29 | -0.0139 | [-0.0232, -0.0058] |
| No magnitude views | AUC | 29 | -0.0010 | [-0.0034, +0.0015] |
| No magnitude views | G-Mean | 29 | 0.0011 | [-0.0034, +0.0066] |
| No magnitude views | F1 | 29 | 0.0000 | [-0.0039, +0.0042] |
| No magnitude views | Precision | 29 | 0.0018 | [-0.0039, +0.0074] |
| No magnitude views | Recall | 29 | -0.0026 | [-0.0097, +0.0050] |
| No magnitude views | Pf | 29 | -0.0039 | [-0.0133, +0.0038] |
| Coverage-only anchors | AUC | 29 | -0.0038 | [-0.0073, -0.0006] |
| Coverage-only anchors | G-Mean | 29 | 0.0052 | [-0.0055, +0.0202] |
| Coverage-only anchors | F1 | 29 | 0.0010 | [-0.0083, +0.0124] |
| Coverage-only anchors | Precision | 29 | -0.0018 | [-0.0104, +0.0063] |
| Coverage-only anchors | Recall | 29 | 0.0077 | [-0.0070, +0.0286] |
| Coverage-only anchors | Pf | 29 | 0.0038 | [-0.0029, +0.0113] |

Tables S15 and S19 use 10,000 paired-system bootstrap resamples after averaging seeds within versions and versions within systems. The new ensemble control uses seed 20261211. Representation-control seeds are 20261211, 20261212 and 20261213 in the displayed control order, sharing each resample across metrics within a control. Earlier intervals for the two unchanged RQ5 controls are retained exactly. Intervals are marginal and condition on the current source pool. All small-effect interventions are retained irrespective of direction or size.
