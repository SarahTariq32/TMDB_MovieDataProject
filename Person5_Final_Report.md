# TMDB Movie Revenue Prediction
**Final project report · BSEFall23 · Person 5**

## Executive summary

This project used the TMDB API to study pre-release box-office revenue prediction for movies released from 2016 through 2026. The modeling sample contained **903 films** with reported revenue from an original snapshot of **1,100 films**. Training cross-validation selected **Random forest, configuration C (Credit encoding only)**. On the **181** held-out films, the model achieved **118.03 million USD MAE**, **200.27 million USD RMSE**, and **0.684 R²**. The revenue-band diagnostics show how accuracy varies across the box-office distribution.

## 1. Problem and objectives

Predict the continuous target **revenue_usd** using movie characteristics that could be available before release, such as budget, runtime, calendar features, and credits. Compare model families and measure the impact of Yeo–Johnson and credit target encoding. Estimate final prediction error on the team's fixed holdout and document where the predictions are least reliable. The target is box-office revenue in nominal USD.

## 2. Data collection and understanding

Person 1 collected 100 eligible films per year using TMDB v3 Discover, sorted by recorded vote count. The collector checked release dates and unique IDs, excluded adult and video records, and requested Details with credits. The 2026 cutoff was **2026-12-06**. The snapshot includes **55** Discover pages and **1,100** Details responses, plus movie IDs and a collection log.

The delivered data has 19 columns spanning identifiers, dates, financial values, language, genres, production countries and company counts, credits, collection membership, runtime, and post-release audience metrics. The raw credits contain **725** distinct director names and **1,732** distinct cast names. There are **945** reported positive budgets and **155** unknown budgets in the cleaned snapshot.

## 3. Cleaning, EDA, and outlier handling

Person 2 audited types, duplicates, cardinality, and missingness, and converted placeholder zeros for budget, revenue, and runtime to missing values. The full cleaned snapshot retained 1,100 rows. Excluding **197** films with missing revenue (**17.9%** of the original snapshot) left **903** modeling rows. The modeling predictors contain missing budgets in 32 rows and missing cast data in 1 row. Person 2 also masked 269 input cells in a separate imputation demonstration.

Person 3 examined distributions, category frequencies, relationships, and Pearson and Spearman correlations. Among movies with reported revenue, the median is **103.22 million USD**, the mean is **230.13 million USD**, and skewness is **3.12**. The upper IQR fence is **636.02 million USD**, with **85** films above it. Person 3 compared percentile clipping and power transforms. Person 5 keeps the reported blockbuster outcomes and evaluates all errors on the original revenue scale.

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

## 7. Model selection and held-out results

The selected model is **Random forest, configuration C (Credit encoding only)**, with **n_estimators=250, min_samples_leaf=3, random_state=42, n_jobs=-1**. The selection criterion was minimum mean training CV MAE across all candidates. Person 4 selected Random forest with configuration D at 131.51 million USD MAE. Including the separate variants found a candidate with 363.50 USD lower mean CV MAE. Both means round to 131.51 million USD. The gap is small relative to fold-to-fold variation, so the ranking follows the prespecified MAE rule and gives little evidence of a practical difference.

| Metric | Training CV mean | Training CV SD | Held-out test | Test − CV mean |
| --- | --- | --- | --- | --- |
| MAE (USD M) | 131.51 | 21.48 | 118.03 | -13.49 |
| MSE (USD M²) | 61,056.0 | 26,456.2 | 40,106.8 | -20,949.2 |
| RMSE (USD M) | 242.34 | 53.95 | 200.27 | -42.07 |
| R² | 0.434 | 0.060 | 0.684 | 0.251 |

Test MAE was 13.49 million USD lower than the mean training CV MAE. The holdout score uses one partition and one refit. CV averages results across smaller fitting partitions. Large individual errors and differences in the sampled titles can affect the comparison.

## 8. Key findings and error patterns

The model underpredicted **68** holdout movies and overpredicted **113**. Its mean signed error (actual minus predicted) was **2.44 million USD**. It underpredicted **15** and overpredicted **8** of the **23** movies with at least 500 million USD in actual revenue. That band's MAE was **309.81 million USD**, and its mean signed residual was **216.48 million USD**.

| Actual revenue band (USD M) | Movies | MAE (USD M) | Mean residual (USD M) | Underpredicted | Overpredicted |
| --- | --- | --- | --- | --- | --- |
| < 50 | 64 | 55.12 | -53.69 | 4 | 60 |
| 50–< 200 | 60 | 78.72 | -33.92 | 26 | 34 |
| 200–< 500 | 34 | 176.06 | 27.47 | 23 | 11 |
| ≥ 500 | 23 | 309.81 | 216.48 | 15 | 8 |

## 9. Limitations and future work

- **Sampling and missing revenue.** Selection favors highly voted titles. The 197 films without revenue were excluded, so the resulting estimates apply to films with reported revenue in this sample. Missingness may differ by year, distribution channel, and market.
- **Heavy-tailed outcomes.** A few very large revenue errors can dominate MSE and RMSE. Errors by revenue band reveal weaknesses obscured by aggregate scores.
- **Time and collection overlap.** The year-stratified split can train on later releases than some validation or holdout films. There are **28** TMDB collections represented in both partitions, covering **30** holdout films in those shared collections. This limits conclusions about future releases and unseen franchises.
- **Feature availability.** TMDB metadata was collected retrospectively. Reported budget, runtime, credits, and collection membership may differ from what was actually available at a defined pre-release date. Vote count influenced sample collection even though it was excluded from model inputs.
- **Earlier holdout exposure.** Person 3 used the full dataset for EDA and inspected distributions for the designated holdout. Person 5 withheld holdout scores from model selection and fitted every learned feature transformation within the corresponding training partition. Prior exploratory exposure limits the independence of the project's overall holdout.
- **Next steps.** Collect time-stamped pre-release attributes and evaluate on a new, later cohort. Use chronological and franchise-grouped validation, investigate missing target coverage, and assess methods aimed at reducing error on the high-revenue tail. Use fresh validation data for any resulting model changes.

## 10. Conclusion

The team assembled, cleaned, and analyzed a real TMDB snapshot and evaluated three regressors with reproducible splits. Person 5 extended the benchmark through controlled ablation and selected **Random forest with configuration C** based on training CV MAE. The final held-out results quantify typical error and error in the high-revenue tail within the current sample. Broader deployment claims require temporally valid data and an independent evaluation cohort.

**Rubric coverage.** The professor's original brief was unavailable. The exact marking weights, required deliverable packaging beyond the requested notebook and report, and any mandatory analyses absent from the team notebooks could not be verified.

Movie metadata provided by [The Movie Database (TMDB)](https://www.themoviedb.org/).
