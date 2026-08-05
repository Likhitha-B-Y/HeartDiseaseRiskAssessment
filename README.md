# HeartDiseaseRiskAssessment

A small Streamlit app that predicts estimated heart disease risk from 13 clinical features using a pre-trained Random Forest model.

## Features
- Interactive Streamlit UI that explains each input feature.
- Random Forest model + StandardScaler for preprocessing (loaded from model artifacts).
- Quick summary, probability bar, and simple risk classification.

## Repository layout
- `HeartDisease_App/` — Streamlit app and model artifacts (`app.py`, `rf_model.pkl`, `scaler.pkl`).
- `heart.csv` — original dataset (UCI Heart Disease dataset) used for prototyping and model training.

## Requirements
- Python 3.8+
- Recommended packages: `streamlit`, `scikit-learn`, `joblib`, `numpy`, `pandas`

Create a `requirements.txt` or install directly:

```
pip install streamlit scikit-learn joblib numpy pandas
```

## Run the app locally
1. From the repository root run:

```
streamlit run HeartDisease_App/app.py
```

2. The app will open in your browser (usually at `http://localhost:8501`).

## Model files
Place the following files next to `HeartDisease_App/app.py`:
- `rf_model.pkl` — trained RandomForestClassifier saved with `joblib`.
- `scaler.pkl` — fitted StandardScaler used to normalize inputs before prediction.

If these files are missing the app will raise an error when attempting to load the model.

## Notes & disclaimer
- Data source: UCI Machine Learning Repository — Heart Disease dataset.
- Implementation note: in this dataset `prediction == 0` corresponds to disease present and `prediction == 1` corresponds to no disease. The app reports a "High Risk" banner when the model predicts class `0` and shows the model's disease probability.
- Medical disclaimer: this tool is for educational and research purposes only and is not a substitute for professional medical advice.

## Contact
For questions or improvements open an issue or edit the repository.
