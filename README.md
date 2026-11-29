# HAR-Sage

**Human Activity Recognition & Machine Learning Analysis Platform** — a mobile-friendly Streamlit application inspired by the multi-tab structure of AlgoSage. This is an ML classification project, not an LLM/RAG chatbot.

## What it does
- Uses the public UCI Human Activity Recognition Using Smartphones dataset.
- Trains a Random Forest as the primary classifier.
- Compares Random Forest, KNN, Decision Tree and SVM.
- Evaluates models using subject-wise GroupKFold cross-validation.
- Reports accuracy, macro precision, macro recall, macro F1 and a confusion matrix on the official test split.
- Predicts a class from a held-out test row or a CSV with 561 feature columns.
- Provides a mobile-friendly Streamlit interface with overview, prediction, comparison, evaluation, dataset explorer, ML explainer and quiz tabs.

## Important scope
No external sensor, Arduino, ESP32, wearable or live phone-sensor permission is required. The demo predicts from pre-computed UCI-HAR feature vectors. It does **not** claim to detect the user's current physical movement in real time.

## Windows setup
1. Install Python 3.12 (64-bit).
2. Extract this folder to a normal location such as `C:\HAR-Sage`.
3. Double-click `setup.bat`.
4. Double-click `train.bat`. This downloads and extracts UCI-HAR, performs grouped cross-validation, trains the Random Forest and saves measured results.
5. Double-click `run.bat`.
6. Open the displayed Streamlit address in Chrome.

Manual commands:
```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python train.py
streamlit run app.py
```

## Use on a mobile phone
**Same Wi-Fi method:** run Streamlit on the laptop with `streamlit run app.py --server.address 0.0.0.0`. Find the laptop's IPv4 address using `ipconfig`, then open `http://LAPTOP-IP:8501` on the phone connected to the same Wi-Fi. Allow Python through Windows Firewall on a trusted private network if prompted.

**Cloud method:** deploy this folder to a Python-compatible hosting service such as Streamlit Community Cloud. Include the generated `models/` and `data/` artifacts in the deployment, or configure training as a deployment setup step. Keep in mind that the initial dataset download and model training may take time.

## Dataset and citations
UCI Machine Learning Repository: Human Activity Recognition Using Smartphones, DOI: 10.24432/C54S4K. The original dataset contains 30 participants, 10,299 windows, 561 engineered features and six activities. The dataset provides a predefined train/test split.

Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). A Public Domain Dataset for Human Activity Recognition Using Smartphones. ESANN.

## Evaluation design
- Cross-validation is performed on the training split only.
- GroupKFold uses subject IDs so the same subject is not in both training and validation portions of a fold.
- The official test split is held out until final evaluation.
- Scaling for KNN and SVM is inside a scikit-learn Pipeline, so scaling is fitted separately inside each CV training fold and avoids leakage.
- Random Forest is not scaled because tree-based models do not require standardization.
- Random seed: 42.

## Generated files
`models/har_random_forest.joblib`, `models/model_comparison.csv`, `models/evaluation.json`, `models/test_predictions.csv`, `data/test_features.csv`, and `data/test_labels.csv`.

Actual scores are generated on the user's machine by `python train.py`; no performance numbers are hard-coded in the application.
