# Streamlit Community Cloud deployment

This cloud entrypoint is `src/dashboard/app_cloud.py`. It loads a compact set of runtime assets from `deployment_assets/` and does not need the local MLflow SQLite database. The original `src/dashboard/app.py` remains the local MLflow-backed dashboard for laptop/viva demonstrations.

## Required deployment assets

Create `deployment_assets/` at the repository root and copy these files from the corresponding local paths:

| Destination in `deployment_assets/` | Source in the local project |
|---|---|
| `fire_weather_dataset_2023_2025.csv` | `data/processed/fire_weather_dataset_2023_2025.csv` |
| `selected_grid_cells.csv` | `data/processed/selected_grid_cells.csv` |
| `wildfire_mlp_best.pt` | `models/wildfire_mlp_best.pt` |
| `feature_scaler.joblib` | `models/feature_scaler.joblib` |
| `final_test_metrics.json` | `reports/evaluation/final_test_metrics.json` |
| `final_test_confusion_matrix.png` | `reports/evaluation/final_test_confusion_matrix.png` |
| `final_test_classification_report.json` | `reports/evaluation/final_test_classification_report.json` |
| `tuning_results.csv` | `reports/hyperparameter_tuning/tuning_results.csv` |
| `best_loss_curve.png` | `reports/hyperparameter_tuning/trial_01_lr_0.001_h_16_8_bs_32/loss_curve.png` |
| `best_training_history.csv` | `reports/hyperparameter_tuning/trial_01_lr_0.001_h_16_8_bs_32/training_history.csv` |

All files in `deployment_assets/` are outside the existing ignore patterns for `data/processed/*.csv` and `models/*.pt`, so GitHub Desktop should show them as new files. These are derived project artifacts; do not copy `.env`, API keys, `.venv`, `mlflow.db`, or `mlartifacts` into the deployment folder.

## Deploy

In Streamlit Community Cloud select:
- Repository: `M-Hasnain-R/WildfireRiskPrediction_PyTorch`
- Branch: `main`
- Main file path: `src/dashboard/app_cloud.py`
- Python version: `3.13` (matches the local project environment)

The app uses Open-Meteo's public forecast endpoint and does not require a NASA API key for live prediction. The packaged checkpoint is the selected checkpoint that was logged and tracked in the local MLflow experiment. The local `app.py` continues to demonstrate loading the logged model directly from MLflow.
