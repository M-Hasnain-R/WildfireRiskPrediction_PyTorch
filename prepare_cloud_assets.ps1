$ErrorActionPreference = "Stop"
$root = (Get-Location).Path
$destination = Join-Path $root "deployment_assets"

$files = @(
    @{ Source = "data\processed\fire_weather_dataset_2023_2025.csv"; Target = "fire_weather_dataset_2023_2025.csv" },
    @{ Source = "data\processed\selected_grid_cells.csv"; Target = "selected_grid_cells.csv" },
    @{ Source = "models\wildfire_mlp_best.pt"; Target = "wildfire_mlp_best.pt" },
    @{ Source = "models\feature_scaler.joblib"; Target = "feature_scaler.joblib" },
    @{ Source = "reports\evaluation\final_test_metrics.json"; Target = "final_test_metrics.json" },
    @{ Source = "reports\evaluation\final_test_confusion_matrix.png"; Target = "final_test_confusion_matrix.png" },
    @{ Source = "reports\evaluation\final_test_classification_report.json"; Target = "final_test_classification_report.json" },
    @{ Source = "reports\hyperparameter_tuning\tuning_results.csv"; Target = "tuning_results.csv" },
    @{ Source = "reports\hyperparameter_tuning\trial_01_lr_0.001_h_16_8_bs_32\loss_curve.png"; Target = "best_loss_curve.png" },
    @{ Source = "reports\hyperparameter_tuning\trial_01_lr_0.001_h_16_8_bs_32\training_history.csv"; Target = "best_training_history.csv" }
)

Write-Host "Preparing Streamlit Community Cloud deployment assets..." -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $destination | Out-Null
$missing = @()
foreach ($file in $files) {
    $sourcePath = Join-Path $root $file.Source
    if (-not (Test-Path $sourcePath -PathType Leaf)) {
        $missing += $file.Source
        continue
    }
    $targetPath = Join-Path $destination $file.Target
    Copy-Item -LiteralPath $sourcePath -Destination $targetPath -Force
    $sizeMB = [math]::Round((Get-Item $targetPath).Length / 1MB, 3)
    Write-Host ("COPIED  {0}  ({1} MB)" -f $file.Target, $sizeMB) -ForegroundColor Green
}

if ($missing.Count -gt 0) {
    Write-Host "`nSome source files were not found:" -ForegroundColor Red
    $missing | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
    throw "Cloud asset preparation incomplete. Check the missing source paths above."
}

Write-Host "`nSUCCESS: all 10 deployment assets are ready in deployment_assets/." -ForegroundColor Green
Write-Host "These assets can now be reviewed and committed through GitHub Desktop." -ForegroundColor Cyan
