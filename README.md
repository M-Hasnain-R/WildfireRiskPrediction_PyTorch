California Wildfire Detection Prediction (PyTorch + MLflow)
A tabular deep-learning project that combines historical wildfire detections from NASA FIRMS with historical and forecast weather data from Open-Meteo. It trains a small PyTorch neural network, tracks experiments with MLflow, and provides a Streamlit dashboard for historical analysis and future NASA FIRMS detection-label estimates for supported California grid cells.
Important limitation: The model estimates whether a NASA FIRMS detection label may be recorded for a selected grid-cell/day. Its class-1 score is not a calibrated probability that a real wildfire will occur. A label of 0 means that no FIRMS detection was recorded in the training data for that grid-cell/local-date; it does not prove that no fire occurred. This is an educational prototype, not an official alert or emergency decision system.

Repository
- GitHub: https://github.com/M-Hasnain-R/WildfireRiskPrediction_PyTorch
- Local dashboard command: streamlit run src/dashboard/app.py      
Project scope
- Study area: California, USA.
- Historical period: 2023-01-01 through 2025-12-31.        
- Fire data: NASA FIRMS VIIRS Suomi-NPP Standard Processing (VIIRS_SNPP_SP).
- Weather data: Open-Meteo Historical Forecast API for training and Open-Meteo Forecast API for live predictions.
- Spatial approach: A California boundary polygon is applied after downloading data within an approximate bounding box. Up to 20 supported grid cells are selected.
- Prediction horizon: Tomorrow through seven days ahead, subject to forecast availability.
- Data type: Tabular data; images are not used to train the model.
Dataset summary from the completed run
Item	Result
NASA FIRMS detections downloaded	124,526
Detections inside the California outline	108,919
Selected grid cells	20
Grid-cell/day records	21,920
Positive labels (fire_detected = 1)	7,087
Negative labels (fire_detected = 0)	14,833
Rows with missing weather features	0
Duplicate grid-cell/date rows	0
The 21,920 records represent 20 grid cells across 1,096 calendar days (including leap year 2024). They are grid-cell/day records, not unique wildfire incidents.
Technology stack
- Python 3.13 (the development environment used for this project)
- Requests
- Pandas
- NumPy
- python-dotenv
- scikit-learn
- Matplotlib
- PyTorch (tested locally with 2.16.0+cpu)
- MLflow (tested locally with 3.19.0)
- Streamlit
The exact dependency list is in [requirements.txt](requirements.txt). Training and inference work on CPU; an NVIDIA GPU, CUDA, or Google Colab is not required.
Model
The project uses a small fully connected neural network (MLP):
10 input features -> 16 neurons -> 8 neurons -> 2 output classes
                         ReLU       ReLU
The ten input features, in order, are:
1. grid_lat
2. grid_lon
3. temperature_2m_mean
4. temperature_2m_max
5. relative_humidity_2m_mean
6. wind_speed_10m_mean
7. wind_speed_10m_max
8. precipitation_sum
9. month
10. day_of_year
The target is fire_detected (0 or 1). The model uses weighted CrossEntropyLoss and the Adam optimizer. FRP (Fire Radiative Power) is used for historical analysis, not as a future-prediction input because the future day's observed FRP is not available before a fire detection.
Chronological data splits
Split	Period	Rows
Training	2023-01-01 to 2024-08-31	12,180
Validation	2024-09-01 to 2024-12-31	2,440
Final test	2025-01-01 to 2025-12-31	7,300
The 2025 period is held out from hyperparameter selection and used for the final evaluation.
Hyperparameter search
Eight configurations were evaluated:
- Learning rate: 0.001, 0.0005
- Hidden-layer sizes: (16, 8), (32, 16)
- Batch size: 32, 64
- Epochs per run: 20
The selected configuration from the completed experiment was learning rate 0.001, hidden layers (16, 8), batch size 32, Adam optimizer, weighted CrossEntropyLoss, with the best validation-loss checkpoint at epoch 11.
Recorded results
These are the results from the completed local experiment; they are reference results and may differ if data or dependencies change.
Metric	Validation (selected run)	Final 2025 test
Loss	0.5177	0.4346
Accuracy	75.04%	79.79%
Precision	63.74%	63.88%
Recall	79.24%	84.99%
F1-score	70.65%	72.94%
Project structure
WildfireRiskPrediction_PyTorch/
├── data/
│   ├── raw/
│   │   ├── california_boundary.geojson
│   │   ├── nasa_firms_california_2023_2025.csv        # generated; ignored by Git
│   │   └── open_meteo_historical_forecast_2023_2025.csv # generated; ignored by Git
│   └── processed/
│       ├── selected_grid_cells.csv                    # generated; ignored by Git
│       └── fire_weather_dataset_2023_2025.csv         # generated; ignored by Git
├── models/                                             # generated model/scaler files
├── reports/                                            # audit, tuning and evaluation outputs
├── src/
│   ├── data_collection/
│   ├── preprocessing/
│   ├── training/
│   ├── prediction/
│   └── dashboard/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
Run locally on Windows
Run all commands from the repository root (the folder containing requirements.txt). PowerShell examples are shown below.
1. Clone or download the repository
git clone https://github.com/M-Hasnain-R/WildfireRiskPrediction_PyTorch.git
cd WildfireRiskPrediction_PyTorch
Alternatively, download the repository ZIP from GitHub and open the extracted WildfireRiskPrediction_PyTorch folder in VS Code.
2. Create and activate a virtual environment
py -3.13 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
The terminal prompt should start with (.venv). The execution-policy command only applies to the current PowerShell process.
3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
4. Configure the NASA FIRMS API key
Copy .env.example to a new file named .env in the repository root. Add your own NASA FIRMS MAP_KEY to .env and keep the other settings unless you intentionally want to change the study area or test coordinates.

Example .env:
FIRMS_MAP_KEY=YOUR_REAL_NASA_MAP_KEY
FIRMS_SOURCE=VIIRS_SNPP_SP
CALIFORNIA_BBOX=-124.5,32.5,-114.1,42.1
TEST_DATE=2025-07-01
TEST_LATITUDE=36.7783
TEST_LONGITUDE=-119.4179
Get a key from the NASA FIRMS website. Never commit or share .env; it contains your private API key. Open-Meteo does not require an API key for the endpoints used by this project.

Ensure data/raw/california_boundary.geojson is present. It is the boundary file used by the preprocessing pipeline.
5. Test both APIs
python -m src.data_collection.test_apis
The script checks NASA FIRMS and Open-Meteo connectivity using the test settings from .env.
6. Collect the historical NASA FIRMS data
python -m src.data_collection.collect_fire_data
Expected output:
data/raw/nasa_firms_california_2023_2025.csv
The collector requests the 2023–2025 historical period in supported date batches. It recreates its output CSV when started. Do not rerun it unless you intend to download the full historical NASA dataset again.
7. Collect weather and build the training dataset
python -m src.data_collection.collect_weather_data
This step filters detections using the California outline, selects up to 20 grid cells, requests historical hourly weather, aggregates it into daily features, and creates the labeled grid-cell/day dataset.

Expected generated files:
data/raw/open_meteo_historical_forecast_2023_2025.csv
data/processed/selected_grid_cells.csv
data/processed/fire_weather_dataset_2023_2025.csv
8. Audit the dataset
python -m src.preprocessing.inspect_dataset
The audit checks row count, date coverage, selected cells, missing values, duplicate grid/date rows, and binary target labels. The completed development run passed all seven automated checks.
9. Train the PyTorch baseline
python -m src.training.train
This trains the baseline MLP, records the training and validation losses, and saves a checkpoint and training reports.
10. Run hyperparameter tuning and MLflow tracking
python -m src.training.tune
This runs eight configurations, compares validation loss, selects the best checkpoint, and logs experiment parameters, metrics, artifacts, and the selected model to MLflow. The script uses a local SQLite tracking database (mlflow.db) and local artifact directory (mlartifacts/).
11. Log and verify the native PyTorch module
python -m src.training.relog_native_model
This step re-logs the selected checkpoint as a native torch.nn.Module in MLflow without retraining. It also reloads the model and runs a tensor smoke test.
12. Run the final 2025 test evaluation
python -m src.training.evaluate_test
This loads the native model from MLflow and evaluates the held-out 2025 period. It creates final metrics, predictions, a confusion matrix, and a classification report under reports/evaluation/.

The evaluation script is designed as a one-time final holdout evaluation and stops if its final metrics file already exists. Do not delete that report and rerun the test set just to tune the model.
Run the applications
Start each service in its own PowerShell terminal, from the repository root, with the .venv environment activated.
MLflow UI — Terminal 1
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
Open: http://127.0.0.1:5000

Use the Model training section to compare tuning runs and inspect parameters, metrics, artifacts, and the logged model.
Streamlit dashboard — Terminal 2
streamlit run src/dashboard/app.py
Open the local URL printed by Streamlit, normally http://localhost:8501.

The dashboard contains:
- Future Prediction: select one of the supported California grid cells and a forecast date; the app retrieves Open-Meteo forecast weather and runs inference with the PyTorch model logged in MLflow.
- Historical EDA: year-wise and month-wise detection cell-days, monthly weather summaries, and FRP analysis.
- Model Performance: final 2025 metrics, confusion matrix, hyperparameter comparison, and best-run loss curves.
To stop either service, focus its terminal and press Ctrl+C.
Important files generated locally
The following files are generated during data collection/training and are intentionally excluded from the Git repository by .gitignore:
- Historical and processed CSV datasets under data/
- PyTorch checkpoints under models/
- MLflow database mlflow.db
- MLflow artifacts directory mlartifacts/
The local dashboard needs the processed dataset, selected grid cells, evaluation/tuning reports, scaler, and MLflow model artifacts. Therefore, after a fresh clone, complete the data collection and model workflow above before launching the dashboard.
Online deployment (Streamlit Community Cloud)
This is a Streamlit application. The suitable hosting path is Streamlit Community Cloud, which deploys Streamlit apps from a GitHub repository and assigns a *.streamlit.app URL. The app entrypoint is:
src/dashboard/app.py
Before deploying, prepare a cloud-ready runtime bundle. A fresh cloud instance does not contain files ignored by Git, and the current dashboard reads local generated data, model/scaler files, reports, and the MLflow tracking database/artifacts. Simply deploying the source repository as it currently stands will therefore not be sufficient and may result in missing-file/model errors.

For a reliable public deployment, first adapt the app to load its small deployment assets from a secure, persistent artifact source (or deliberately include the required non-secret runtime artifacts in the repository after reviewing their size and licensing). Do not upload .env, API keys, local virtual environments, or the whole MLflow database. Keep any secrets in the hosting platform's secrets settings. Once the runtime assets are available to the hosted app:
1. Push the completed code and deployment assets to GitHub.
2. Sign in at Streamlit Community Cloud with GitHub and authorize the repository.
3. Choose Create app.
4. Select repository M-Hasnain-R/WildfireRiskPrediction_PyTorch, branch main, and main file path src/dashboard/app.py.
5. Set the app URL/subdomain and deploy.
6. Test all three dashboard tabs and a future prediction on the hosted URL.
See the official Streamlit deployment guide, file organization guide, and secrets management guide.

URL for submission: after a successful deployment, copy the actual https://<your-app-name>.streamlit.app address from Streamlit Community Cloud. Do not submit the example https://your-project.vercel.app placeholder for this Streamlit app unless the instructor explicitly requires Vercel hosting.
Data sources
- NASA FIRMS
- Open-Meteo Historical Forecast API
- Open-Meteo Forecast API
Author
Muhammad Hasnain Raza
GitHub: @M-Hasnain-R

## Windows installation tip
If installing torch fails because the file path is too long, create the virtual environment in a short folder, for example `C:\venvs\pt`.
Group Project — Programming for AI, 3rd Semester Group Name : "SyNtaX_ErRor"

Member 1: [Muhammad Hasnain Raza (2025-AI-417)]
Member 2: [Urooj Iftikhar (2025-AI-386)]
Member 3: [Amrat Zaib (2025-AI-378)]
Member 4: [Muhammad Arslan Razzaq (2025-AI-389)]





