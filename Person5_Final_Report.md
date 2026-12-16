# TMDB Movie Revenue Prediction
**Final project report · BSEFall23 · Person 5**

## Executive summary

This project used the TMDB API to study pre-release box-office revenue prediction for movies released from 2016 through 2026. The modeling sample contained **903 films** with reported revenue from an original snapshot of **1,100 films**. Training cross-validation selected **Random forest, configuration C (Credit encoding only)**. On the **181** held-out films, the model achieved **118.03 million USD MAE**, **200.27 million USD RMSE**, and **0.684 R²**. The updated evaluation incorporates Person 3's training-only EDA and Person 4's grouped feature search and Ridge tuning.

## Reproduce the integrated notebook

Open **Person5_Evaluation_Final_Report.ipynb** from the repository root and run all cells in a fresh Python kernel. Keep the committed **tmdb_data/** directory and **collect_tmdb.py** and **preprocessing_pipeline.py** beside the notebook. Required packages are NumPy, pandas, SciPy, scikit-learn, Matplotlib, seaborn, joblib, threadpoolctl, and the Jupyter/IPython runtime. The setup cell lists the versions used. The default run reconstructs and verifies the approved dataset offline. Section 2 provides an optional live TMDB collection helper for a new output directory with internet access and the TMDB read token supplied through the environment.

## 1. Problem and objectives

Predict the continuous target **revenue_usd** using movie characteristics that could be available before release, such as budget, runtime, calendar features, and credits. Compare model families, evaluate supervised feature selection and tuning, and measure the impact of Yeo–Johnson and credit target encoding. Estimate final prediction error on the team's fixed holdout and document where the predictions are least reliable. The target is box-office revenue in nominal USD.

## 2. Data collection and understanding

Person 1 collected 100 eligible films per year using TMDB v3 Discover, sorted by recorded vote count. The collector checked release dates and unique IDs, excluded adult and video records, and requested Details with credits. The 2026 cutoff was **2026-12-06**. The snapshot includes **55** Discover pages and **1,100** Details responses, plus movie IDs and a collection log. The integrated notebook checks each selected ID against its recorded Discover page and rebuilds every raw CSV row from its archived Details response.

The delivered data has 19 columns spanning identifiers, dates, financial values, language, genres, production countries and company counts, credits, collection membership, runtime, and post-release audience metrics. The raw credits contain **725** distinct director names and **1,732** distinct cast names. There are **945** reported positive budgets and **155** unknown budgets in the cleaned snapshot.

## 3. Cleaning, EDA, and outlier handling

Person 2 audited types, duplicates, cardinality, and missingness, and converted placeholder zeros for budget, revenue, and runtime to missing values. The full cleaned snapshot retained 1,100 rows. Excluding **197** films with missing revenue (**17.9%** of the original snapshot) left **903** modeling rows. The modeling predictors contain missing budgets in 32 rows and missing cast data in 1 row. The integrated notebook reconstructs both cleaned tables from the raw CSV and checks their ordered rows and values against the committed copies. Person 2's controlled experiment masks **269** input cells on a separate copy. The demonstration fits median and mode imputers, encoders, and numerical scaling on the 722 training rows and verifies their in-memory serialization.

Person 3 examined distributions, category frequencies, relationships, and Pearson and Spearman correlations. Among the 722 training movies, the median is **104.41 million USD**, the mean is **228.59 million USD**, and skewness is **3.23**. The upper IQR fence is **653.87 million USD**, with **66** films above it. Budget was the strongest permitted numeric correlate of revenue (Pearson **0.613**, Spearman **0.655**). Vote count had a Pearson correlation of **0.564** and was used only for EDA. Person 3's 1st–99th percentile clipping reduced training revenue skewness to **2.22** as a diagnostic. Person 3 also compared log1p, Box–Cox, and Yeo–Johnson. In the recomputed inner-validation comparison, mean raw target skewness was 2.680 and Yeo–Johnson changed it to -0.032. Person 3 verified a training-fitted Yeo–Johnson target transform with an inverse round trip. The evaluated regressors use the original revenue scale in millions, retaining the blockbuster outcomes.

## 4. Feature engineering and advanced techniques

The allowed inputs cover budget, runtime, production-company count, release year and month, collection membership, language, genres, production countries, directors, and top cast. Movie ID, title, release date, the constant adult flag, popularity, vote average, and vote count are excluded from model inputs.

Person 2's reusable preprocessing fits numeric median imputation and scaling, Boolean and categorical mode handling, language one-hot encoding, and genre and country multi-hot encoding. Person 4 adds cyclical month features and a missing-budget flag. Yeo–Johnson, when enabled, replaces standardized budget, runtime, and company count with fold-fitted, median-imputed power-transformed values. Credit encoding, when enabled, produces one feature each for directors and top cast from smoothed means of log1p revenue, using a smoothing weight of 10 and a fitting-partition prior for missing and unseen names.

## 5. Split, model development, and evaluation

Person 5 verified the exact Person 4 split of **722 training and 181 holdout films**, stratified by release year with seed 42. The ordered movie IDs matched the reference fingerprints for both partitions. Training comparisons used the same five shuffled, year-stratified folds with seed 42. Person 4's models were a median dummy, Ridge with alpha 10.0, and Random Forest with 250 trees, minimum leaf size 3, seed 42, and all available workers. Model outputs in millions were converted to USD and clipped at zero, matching Person 4.

Each outer fold fitted fresh imputers, vocabularies, scalers, and applicable power transforms. Credit training values were cross-fitted inside that fold's training partition. Its validation data used credit maps from that training partition only. The final model used the same fitting and transformation rules with all 722 training rows. Checks verified disjoint indices, complete cross-fit coverage, missing and unseen credit fallback, and invariance of a film's encoded credit values to its own target.

## 6. Person 4 benchmark and Person 5 ablation

These Person 4 configurations reproduced every published CV value to its saved precision. Person 5 also calculated MSE. CV table values are **means ± sample standard deviations across folds**. Dollar metrics are shown in USD millions and MSE in squared USD millions.

| Model | Configuration | MAE (USD M) | MSE (USD M²) | RMSE (USD M) | R² |
| --- | --- | --- | --- | --- | --- |
| Random forest | D | 131.51 ± 21.77 | 60,996.5 ± 26,516.3 | 242.19 ± 54.11 | 0.435 ± 0.060 |
| Ridge | D | 147.98 ± 22.47 | 66,205.0 ± 34,866.0 | 250.15 ± 67.36 | 0.410 ± 0.018 |
| Median baseline | Reference | 190.75 ± 37.19 | 128,435.8 ± 67,280.1 | 348.37 ± 94.05 | -0.142 ± 0.040 |

Configuration **A** is the base. **B** adds Yeo–Johnson only. **C** adds credit encoding only. **D** adds both. The median reference stays fixed.

| Model | Configuration | MAE (USD M) | MSE (USD M²) | RMSE (USD M) | R² |
| --- | --- | --- | --- | --- | --- |
| Ridge | A | 142.38 ± 21.70 | 62,073.0 ± 27,874.6 | 243.91 ± 56.82 | 0.430 ± 0.046 |
| Ridge | B | 148.01 ± 22.77 | 66,056.6 ± 34,693.2 | 249.89 ± 67.18 | 0.412 ± 0.017 |
| Ridge | C | 142.40 ± 21.22 | 62,292.2 ± 28,034.4 | 244.34 ± 56.90 | 0.428 ± 0.047 |
| Ridge | D | 147.98 ± 22.47 | 66,205.0 ± 34,866.0 | 250.15 ± 67.36 | 0.410 ± 0.018 |
| Random forest | A | 133.06 ± 22.48 | 63,300.2 ± 27,137.3 | 246.70 ± 55.20 | 0.414 ± 0.058 |
| Random forest | B | 133.07 ± 22.88 | 63,231.3 ± 27,258.1 | 246.51 ± 55.50 | 0.416 ± 0.057 |
| Random forest | C | 131.51 ± 21.48 | 61,056.0 ± 26,456.2 | 242.34 ± 53.95 | 0.434 ± 0.060 |
| Random forest | D | 131.51 ± 21.77 | 60,996.5 ± 26,516.3 | 242.19 ± 54.11 | 0.435 ± 0.060 |

Changes relative to each model's configuration A follow. Lower MAE, MSE, and RMSE and higher R² indicate better validation performance.

| Model | Configuration | Δ MAE (USD M) | Δ MAE (%) | Δ MSE (USD M²) | Δ RMSE (USD M) | Δ R² |
| --- | --- | --- | --- | --- | --- | --- |
| Ridge | A | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Ridge | B | 5.622 | 3.948 | 3983.577 | 5.984 | -0.019 |
| Ridge | C | 0.013 | 0.009 | 219.214 | 0.432 | -0.002 |
| Ridge | D | 5.6 | 3.933 | 4132.002 | 6.244 | -0.02 |
| Random forest | A | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Random forest | B | 0.008 | 0.006 | -68.886 | -0.193 | 0.001 |
| Random forest | C | -1.549 | -1.164 | -2244.143 | -4.365 | 0.02 |
| Random forest | D | -1.549 | -1.164 | -2303.678 | -4.517 | 0.02 |

- **Ridge.** Yeo–Johnson only increases mean MAE by 5.62 million USD (3.95%). Credit encoding only increases mean MAE by 0.01 million USD (0.01%). Yeo–Johnson + credits increases mean MAE by 5.60 million USD (3.93%).
- **Random forest.** Yeo–Johnson only increases mean MAE by 0.01 million USD (0.01%). Credit encoding only reduces mean MAE by 1.55 million USD (1.16%). Yeo–Johnson + credits reduces mean MAE by 1.55 million USD (1.16%).

## 7. Grouped feature selection and Ridge tuning

The updated Person 4 notebook uses grouped encoded columns, so all indicators for a category such as genre enter or leave together. Forward search adds one group at a time from an empty set. Backward elimination removes one at a time from the full 14. Each path chooses the step with minimum mean MAE at alpha 10. Person 4 compared the full and selected features over alpha values 0.01, 0.1, 1, 10, 100, and 1000. The Random Forest hyperparameters stayed fixed.

On Person 4's original development folds, both searches chose the same ten groups. They were budget_missing, budget_usd, directors_target_encoded, genres, in_collection, original_language, release_month_cos, release_month_sin, release_year, top_cast_target_encoded. The following values were reproduced from the current notebook. The same folds guided the searches and supplied these scores, so those scores describe development and can be optimistic.

| Subset | Count | Alpha | R² | MAE (USD M) | MSE (USD M²) | RMSE (USD M) |
| --- | --- | --- | --- | --- | --- | --- |
| Full | 14 | 10.0 | 0.410 | 147.98 | 66,205.0 | 250.15 |
| Forward | 10 | 10.0 | 0.412 | 146.83 | 66,651.8 | 250.46 |
| Backward | 10 | 10.0 | 0.412 | 146.83 | 66,651.8 | 250.46 |
| Full | 14 | 100.0 | 0.404 | 146.53 | 67,459.0 | 251.99 |

Person 5 repeated forward and backward search, and the alpha grid where applicable, inside each outer training partition. An outer validation partition supplies scores only after its training partition chooses groups and alpha. Nested selection used the same Person 2 pipeline, Yeo–Johnson and credit encoding as configuration D. Feature group counts are distinct from encoded column counts.

| Configuration | MAE (USD M) | MSE (USD M²) | RMSE (USD M) | R² | Delta MAE (USD M) |
| --- | --- | --- | --- | --- | --- |
| D | 147.98 ± 22.47 | 66,205.0 ± 34,866.0 | 250.15 ± 67.36 | 0.410 ± 0.018 | 0.0 |
| D · full tuned | 146.70 ± 21.79 | 66,090.3 ± 35,179.1 | 249.78 ± 68.03 | 0.413 ± 0.014 | -1.287 |
| D · forward | 150.46 ± 23.19 | 67,863.8 ± 35,151.6 | 253.35 ± 67.78 | 0.395 ± 0.035 | 2.475 |
| D · backward | 150.46 ± 23.19 | 67,863.8 ± 35,151.6 | 253.35 ± 67.78 | 0.395 ± 0.035 | 2.475 |
| D · forward tuned | 150.46 ± 23.19 | 67,863.8 ± 35,151.6 | 253.35 ± 67.78 | 0.395 ± 0.035 | 2.475 |
| D · backward tuned | 150.46 ± 23.19 | 67,863.8 ± 35,151.6 | 253.35 ± 67.78 | 0.395 ± 0.035 | 2.475 |

| Outer procedure | Groups per fold | Encoded columns per fold |
| --- | --- | --- |
| D · backward | 6–10 | 22–35 |
| D · backward tuned | 6–10 | 22–35 |
| D · forward | 6–10 | 22–35 |
| D · forward tuned | 6–10 | 22–35 |
| D · full tuned | 14–14 | 36–39 |

Relative to full Ridge D at alpha 10, the nested forward and backward searches changed MAE by +2.48 and +2.48 million USD. Tuning on the full feature set changed it by -1.29 million USD. Negative changes indicate improvement. Group and column counts can differ because each outer training partition chooses its own groups and learns its own category vocabulary. The lowest-MAE nested Ridge route was **D · full tuned**, at **146.70 million USD**. Fold-level scores and actual chosen group lists and alphas are saved in the notebook.

## 8. Model selection and held-out results

The selected model is **Random forest, configuration C (Credit encoding only)**, with **n_estimators=250, min_samples_leaf=3, random_state=42, n_jobs=-1**. The selection criterion was minimum mean training CV MAE across all candidates. The updated Person 4 handoff is Random Forest D with all 14 groups. The selected candidate leads it by 363.50 USD in mean CV MAE. At million-dollar reporting precision these configurations are effectively tied, and the observed difference is small relative to fold variation. The previous Person 5 specification (Random Forest with credits only) scored 131.51 million USD when refitted and validated in this run. The selected candidate's MAE advantage over that specification is 0.00 USD. The chosen feature groups were budget_missing, budget_usd, directors_target_encoded, genres, in_collection, original_language, production_company_count, production_countries, release_month, release_month_cos, release_month_sin, release_year, runtime_minutes, top_cast_target_encoded.

| Metric | Training CV mean | Training CV SD | Held-out test | Test − CV mean |
| --- | --- | --- | --- | --- |
| MAE (USD M) | 131.51 | 21.48 | 118.03 | -13.49 |
| MSE (USD M²) | 61,056.0 | 26,456.2 | 40,106.8 | -20,949.2 |
| RMSE (USD M) | 242.34 | 53.95 | 200.27 | -42.07 |
| R² | 0.434 | 0.060 | 0.684 | 0.251 |

| Metric | Previous Person 5 (published) | Current Person 4 handoff (D) | Current Person 5 (selected) |
| --- | --- | --- | --- |
| MAE (USD M) | 118.03 | 118.11 | 118.03 |
| MSE (USD M²) | 40,106.8 | 40,171.6 | 40,106.8 |
| RMSE (USD M) | 200.27 | 200.43 | 200.27 |
| R² | 0.684 | 0.684 | 0.684 |

The recomputed test metrics agree with the previous Person 5 values at published precision. Person 4's 181-row handoff was reproduced using its fixed Random Forest D specification, including its saved preview. Both sets of holdout scores were computed after locking the Person 5 selection.

Test MAE was 13.49 million USD lower than the mean training CV MAE. The holdout score uses one partition and one refit. CV averages results across smaller fitting partitions. Large individual errors and differences in the sampled titles can affect the comparison.

### Three-model test-set comparison

All models use the same 181 films in the same order. The median baseline predicts the training median of 104.41 million USD for every film. Ridge uses Person 4's tuned finalist at **alpha 100**, all 14 groups (40 columns), median imputation, scaling and categorical encoding, Yeo–Johnson on budget, runtime and company count, and cross-fitted director and cast encodings. Its outer validation score comes from the full-feature nested tuning procedure. Random Forest uses the locked configuration C with cross-fitted credit encoding. All predictions are clipped at zero.

| Model | MAE (Million USD) | MSE (Squared Million USD) | RMSE (Million USD) | R² |
| --- | --- | --- | --- | --- |
| Median Baseline | 199.87 | 144,475.3 | 380.10 | -0.137 |
| Ridge Regression | 143.04 | 60,590.9 | 246.15 | 0.523 |
| Random Forest Regression | **118.03** | **40,106.8** | **200.27** | **0.684** |

**Random Forest Regression** achieved the lowest test MAE. Random Forest Regression achieved the lowest MSE, Random Forest Regression the lowest RMSE, and Random Forest Regression the highest R². Relative to the median baseline, Ridge and Random Forest reduced MAE by **28.44%** and **40.95%**, respectively. The complete MAE ranking agrees with training cross-validation. The median ignores film-level predictors. Ridge can use signals such as budget and release timing, while Random Forest can also capture nonlinear relationships and interactions. These differences can help explain the ranking, although the comparison cannot isolate which features caused it. Random Forest C was selected using training CV before scoring. The test ranking is descriptive, and these films have been evaluated previously.

## 9. Key findings and error patterns

The model underpredicted **68** holdout movies and overpredicted **113**. Its mean signed error (actual minus predicted) was **2.44 million USD**. It underpredicted **15** and overpredicted **8** of the **23** movies with at least 500 million USD in actual revenue. That band's MAE was **309.81 million USD**, and its mean signed residual was **216.48 million USD**.

| Actual revenue band (USD M) | Movies | MAE (USD M) | Mean residual (USD M) | Underpredicted | Overpredicted |
| --- | --- | --- | --- | --- | --- |
| < 50 | 64 | 55.12 | -53.69 | 4 | 60 |
| 50–< 200 | 60 | 78.72 | -33.92 | 26 | 34 |
| 200–< 500 | 34 | 176.06 | 27.47 | 23 | 11 |
| ≥ 500 | 23 | 309.81 | 216.48 | 15 | 8 |

Training fitted MAE was **72.39 million USD**, compared with the CV and holdout errors above. Training fitted error is descriptive because the regressors were fitted to those films. budget_usd accounts for 48.8% of total impurity reduction. This reflects splits in the fitted training model. Correlated inputs can share importance, and groups with more possible split points can receive more weight.

## 10. Limitations and future work

- **Sampling and missing revenue.** Selection favors highly voted titles. The 197 films without revenue were excluded, so the resulting estimates apply to films with reported revenue in this sample. Missingness may differ by year, distribution channel, and market.
- **Heavy-tailed outcomes.** A few very large revenue errors can dominate MSE and RMSE. Errors by revenue band reveal weaknesses obscured by aggregate scores.
- **Time and collection overlap.** The year-stratified split can train on later releases than some validation or holdout films. There are **28** TMDB collections represented in both partitions, covering **30** holdout films in those shared collections. This limits conclusions about future releases and unseen franchises.
- **Feature availability.** TMDB metadata was collected retrospectively. Reported budget, runtime, credits, and collection membership may differ from what was actually available at a defined pre-release date. Vote count influenced sample collection even though it was excluded from model inputs.
- **Earlier holdout exposure.** At the latest baseline, Person 3 restricts its EDA and transformation comparisons to the 722 training films. Earlier revisions used broader EDA, and the previous Person 5 submission already scored these same 181 films. The present ranking and tuning use training data exclusively. The holdout results are a repeated evaluation on the original split.
- **Next steps.** Collect time-stamped pre-release attributes and evaluate on a new, later cohort. Use chronological and franchise-grouped validation, investigate missing target coverage, and assess methods aimed at reducing error on the high-revenue tail. Use fresh validation data for any resulting model changes.

## 11. Conclusion

The team assembled, cleaned, and analyzed a real TMDB snapshot and evaluated three regressors with reproducible splits. Person 5 extended the benchmark through controlled ablation and nested evaluation of feature search and tuning, then selected **Random forest with configuration C** based on training CV MAE. The final held-out results quantify typical error and error in the high-revenue tail within the current sample. Random Forest Regression had the lowest MAE in the three-model holdout comparison. Broader deployment claims require temporally valid data and an independent evaluation cohort.

## Known requirement coverage

The labels below follow the supplied integration request. They do not establish the numbering or contents of the unavailable professor rubric.

| Requirement | Description | Responsibility and source | Integrated section | Implementation | Verification |
| --- | --- | --- | --- | --- | --- |
| A | Problem, aims, research questions, source and scope | Team introduction | §1 | Present | Reviewed |
| B | Selection, pagination, archived feature extraction and dataset verification | Person 1 · collection notebook and collect_tmdb.py | §2 | Executable | CSV rows, IDs and archive verified |
| B live | Optional fresh TMDB collection to a separate directory | Person 1 · collect_tmdb.py | §2 | Opt-in | Offline path executed. Live call requires a token |
| C | Dimensions, dictionary, field types, numeric and category profiles, quality | Persons 1–3 · collection, data audit and EDA notebooks | §§3, 7 | Executable | Schema, statistics and category tables |
| D | Duplicates, invalid/unknown values, date checks and target filtering | Person 2 · audit notebook and preprocessing_pipeline.py | §4 | Executable | Reconstructed tables match committed files |
| E | Controlled missingness, imputation, encoding, scaling and serialization | Person 2 · audit notebook and preprocessing_pipeline.py | §6 | Executable | Mask, learned fills and round-trip checked |
| F | Exact stratified split, disjoint rows, aligned IDs and targets | Persons 3–5 · modeling notebooks | §5 | Executable | Approved ordered-ID fingerprints |
| G | Train-only distributions, relationships, genres, years and correlations | Person 3 · EDA notebook | §7 | Executable | Tables, figures and correlation reproduced |
| H | Skewness, IQR, outlier examples, clipping and power transforms | Person 3 · EDA notebook | §8 | Executable | 66 upper outliers, plots and inverse round-trip |
| I | Pre-release features, derived predictors, exclusions and credit encoding | Person 4 · updated modeling notebook | §9 | Executable | Feature and encoding checks |
| J | Grouped forward/backward paths and nested selection | Persons 4–5 · modeling and evaluation | §§12–13 | Executable | Groups, paths and held-out fold scores |
| K | Median, Ridge and forest definitions, training and handoff | Persons 4–5 · modeling and evaluation | §§10, 14–15 | Executable | Three models and handoff verified |
| L | Six Ridge alphas, before/after and nested tuning | Persons 4–5 · modeling and evaluation | §§12–13 | Executable | Grid, fold choices and alpha 100 comparison |
| M | Fold-level metrics, CV means, SD and comparison | Persons 4–5 · modeling and evaluation | §§10, 13–14 | Executable | Published CV reproduced |
| N | Yeo–Johnson, nested OOF credits and A–D ablation | Persons 3–5 · EDA, modeling and evaluation | §§8–9, 11 | Executable | Fold-local fit and ablation scores |
| O | Training-CV selection, settings and feature groups | Person 5 · evaluation | §14 | Executable | Random Forest C locked before test scoring |
| P | Three models, one 181-film holdout, four metrics each | Person 5 · evaluation | §15 | Executable | Predictions saved and 12 metrics independently checked |
| Q | Figures, residuals, revenue-band errors and interpretation | Persons 2–5 · audit, EDA, modeling and evaluation | §§4, 7–8, 10–11, 13, 15 | Executable | All figures generated and saved |
| R | Consolidated report, limitations and findings | Person 5 · report | §17 | Executable | Embedded and standalone text match |
| Markdown explanations | Actual Markdown after each code cell and its output | Teacher requirement relayed by teammate | §§1–17 | Present | 48 of 48 verified. Zero remaining violations |
| Original rubric | Professor brief and marking criteria | Unavailable in supplied project files | §16 | Unverified | Coverage limited to known requirements |

The teacher requirement relayed by the teammate calls for a genuine Markdown explanation immediately after every code cell and its output. All **48 of 48** code cells meet this standard. The initial audit found **18** cells without immediate Markdown and **21** followed by unrelated or inadequate Markdown. The revision addressed all **39** deficiencies and moved **13** interpretation outputs into Markdown cells, retaining the comparison table as an executed output. The final audit found **zero** missing or empty explanations and **zero** known Markdown violations.

**Rubric coverage.** The professor's original brief was unavailable. The exact marking weights, required deliverable packaging beyond the requested notebook and report, and any mandatory analyses absent from the team notebooks could not be verified.

Movie metadata provided by [The Movie Database (TMDB)](https://www.themoviedb.org/).
