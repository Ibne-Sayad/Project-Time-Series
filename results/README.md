# Results Layout

Generated outputs are grouped by pipeline stage.

```text
results/
  01_features/                  Window-level and subject-level feature tables
  02_ml_tables/                 Left/right/both ML-ready tables
  03_holdout_classification/    5-classifier holdout models, metrics, predictions, confusion matrices
  04_full_cv/                   Full-dataset cross-validation models, metrics, predictions, confusion matrices
  05_regression/                Weight-regression models, metrics, and plots
  06_visualizations/            Feature distribution and exploratory plots from active visualization scripts
  archive_legacy/               Older exploratory or superseded outputs
```

Run scripts from the project root so these relative paths resolve correctly.
