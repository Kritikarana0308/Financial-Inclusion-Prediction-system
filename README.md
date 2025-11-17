Financial Inclusion Prediction System

A comprehensive Streamlit-based analytic dashboard designed to visualize financial inclusion across Indian districts and provide live machine learning predictions using an XGBoost model.
Built for research, analytics, and government/NGO decision support.

🚀 Key Features
🔍 1. Interactive Data Exploration

Filter by district, state, inclusion score range.

View normalized feature metrics, heatmaps, histograms, and category breakdowns.

Smart UI with metrics cards, charts & summary stats.

🗺️ 2. Geo-Spatial Visualizations

Choropleth heatmaps using:

State-level GeoJSON

District-level TopoJSON

Auto-detection of missing/mismatched names.

Auto-generated mismatch_report.csv.

🌐 3. Automatic District Geocoding (Nominatim)

Auto-fetch latitude/longitude for any district.

Cached in coords_cache.csv for faster reloads.

Supports 500+ districts.

🤖 4. Live ML Prediction Panel

Accepts feature inputs:

literacy rate

internet penetration

bank branches per 100k

poverty rate

PMJDY accounts

urbanization %

Predicts Inclusion Score using an XGBoost model.

Supports:

joblib-loaded sklearn pipelines

raw xgboost.Booster

dict-based serialized models

📝 5. Save & Export

Save prediction inputs → saved_prediction_cases.csv

Download last record as CSV

Export:

PDF report (charts + prediction)

Filtered dataset

Mismatch report

All charts exported using Kaleido.

📂 Project Structure
Financial_Inclusion_Project/
│
├── app.py
├── final_merged_sample.csv
├── xgb_district_inclusion_sample.pkl
├── india_states.geojson
├── india_districts_topo.json
├── coords_cache.csv
├── mappings.csv        (optional, for fixing district name mismatches)
├── saved_prediction_cases.csv
│
├── exports/
│   ├── report_*.pdf
│   └── chart_*.png
│
└── README.md

🛠️ Installation (Local Setup)
1️⃣ Create and activate virtual environment (Windows)
python -m venv venv
venv\Scripts\activate

2️⃣ Install dependencies
pip install -r requirements.txt

3️⃣ Run the Streamlit app
streamlit run app.py

🌐 Deployment (Streamlit Community Cloud)

Push your full project to GitHub

Go to: https://share.streamlit.io

Click New App

Configure:

Setting	Value
Repository	Kritikarana0308/Financial-Inclusion-Prediction-system
Branch	main
File	app.py

Click Deploy (deployment link : https://financial-inclusion-prediction-system.streamlit.app/)

Streamlit auto-installs packages using requirements.txt

Optional — Secrets (if using APIs)

Go to App → Settings → Secrets

MAPBOX_TOKEN = "your-token-here"

📦 requirements.txt

Suggested minimal deployment set:

streamlit
pandas
numpy
plotly
pydeck
scikit-learn
joblib
xgboost
geopy
fpdf
kaleido
rapidfuzz

🎯 Future Enhancements

LSTM-based or hybrid predictive models

Monthly/temporal inclusion trends

API-based real-time district info

Compare districts automatically using similarity scoring
