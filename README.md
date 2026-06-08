# Time Series Gait Analysis Project

This repository contains a research workflow for processing gait time-series data, extracting features, visualizing subject/window patterns, and training Parkinson/control classification and regression models.

## Project Layout

```text
Project_TimeSeries/
  data/                         Raw gait recordings and demographics.xls
  reports/                      Written reports or exported summaries
  results/                      Generated outputs grouped by pipeline stage
  scripts/
    00_data_ingestion/          Data conversion and demographic summaries
    01_feature_engineering/     Window feature extraction and PCA/t-SNE feature tables
    02_modeling/                Deliverable 2 ML table preparation, classifiers, CV, regression
    03_visualization/           Plotting scripts for summaries and feature distributions
    archive/                    Older exploratory or superseded scripts
  docs/                         Notes, archived notebooks, and old placeholders
```

## Main Workflow

Run commands from the project root so relative paths such as `data/` and `results/` resolve correctly.

```powershell
python .\scripts\01_feature_engineering\step2_features_pca_tsne.py
python .\scripts\02_modeling\d2_01_prepare_ml_tables.py
python .\scripts\02_modeling\d2_02_classification_models_5clf.py
python .\scripts\02_modeling\d2_03_cv_full_dataset_models.py
python .\scripts\02_modeling\d2_04_regression_weight.py
```

Optional plotting scripts:

```powershell
python .\scripts\03_visualization\d2_04b_plot_regression_metrics.py
python .\scripts\03_visualization\feature_visualizations.py
python .\scripts\03_visualization\plot_feature_distribution_combined.py
python .\scripts\03_visualization\visualization_3d_pca_tsne_1s_500ms.py
```

## Key Inputs

- `data/demographics.xls`
- `data/*.txt`
- `results/01_features/features_windows.csv`

## Key Outputs

- `results/01_features/features_windows.csv`
- `results/01_features/features_subject_agg.csv`
- `results/02_ml_tables/d2_left_features.csv`
- `results/02_ml_tables/d2_right_features.csv`
- `results/02_ml_tables/d2_both_features.csv`
- `results/03_holdout_classification/`
- `results/04_full_cv/`
- `results/05_regression/`
- `results/06_visualizations/`

## Selected Figures

Small representative plots are included in `reports/figures/` for quick review:

![Subject PCA scatter](reports/figures/subject_pca_scatter.png)

![Feature correlation heatmap](reports/figures/feature_corr_heatmap.png)

![Full-CV random forest confusion matrix](reports/figures/cv_full_cm_both_rf.png)

![Weight regression metrics](reports/figures/d2_reg_weight_metrics_plot.png)

## Python Dependencies

The scripts use:

- `numpy`
- `pandas`
- `matplotlib`
- `seaborn`
- `scikit-learn`
- `xgboost`
- `joblib`
- Excel reader support for `.xls`, usually `xlrd`

## Notes

- `data/` is treated as raw input data and should not be changed casually.
- `results/` contains generated artifacts grouped by pipeline stage. Re-running scripts may overwrite some files.
- `scripts/archive/` keeps older scripts that may be useful for tracing earlier experiments.
- `docs/archive/data_analysis.ipynb` keeps the old exploratory notebook outside the main workflow.
- `results/archive_legacy/` keeps older exploratory or superseded result files outside the active pipeline.
