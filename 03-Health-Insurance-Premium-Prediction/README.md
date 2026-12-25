# Health Insurance Premium Prediction

A beginner-to-intermediate machine learning project that estimates an illustrative health-insurance premium from customer and plan information.

> **Important:** The included dataset is synthetic and generated for learning. It is not real customer data and does not represent actual insurer pricing, underwriting rules, medical advice, or a quote. Treat predictions as educational estimates only.

## Project structure

```text
03-Health-Insurance-Premium-Prediction/
├── app/
│   └── app.py                  # Streamlit prediction interface
├── dataset/
│   └── health_insurance_premium.csv
├── models/                     # Created after training
├── notebooks/
│   └── 01_eda_and_modeling.ipynb
├── outputs/                    # Evaluation report and plots
├── src/
│   └── train.py                # Preprocessing, model comparison, save pipeline
├── .gitignore
├── README.md
└── requirements.txt
```

## 1. Setup (Windows PowerShell)

Open the project folder in VS Code or PyCharm, then run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this once in the same terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

## 2. Train and compare models

From the project root:

```powershell
python src/train.py
```

The script:
- Loads and validates the dataset.
- Separates input features from the target (`annual_premium`).
- Uses a preprocessing pipeline for numeric and categorical columns.
- Compares Linear Regression, Random Forest and Gradient Boosting.
- Reports MAE, RMSE and R² on a held-out test set.
- Saves the best full preprocessing + model pipeline to `models/best_model.joblib`.
- Saves metrics to `outputs/model_metrics.csv` and a feature-importance chart when supported.

## 3. Run the Streamlit app

Train the model first, then run:

```powershell
streamlit run app/app.py
```

Enter customer and plan details. The app displays the estimated annual premium and monthly equivalent. The monthly amount is simply annual premium divided by 12; actual insurer installment schedules may differ.

## Features used

- `age`: age in years
- `sex`: category used in this synthetic teaching dataset
- `bmi`: body mass index
- `children`: number of dependents/children
- `smoker`: smoking status
- `region`: broad illustrative region
- `coverage`: basic, standard or premium
- `plan_type`: individual or family

Target:
- `annual_premium`: illustrative annual premium amount in INR

`monthly_premium` is included for exploration but is not used as an input feature.

## Evaluation

- **MAE:** average absolute prediction error, in INR.
- **RMSE:** penalizes larger errors more strongly, in INR.
- **R²:** proportion of target variation explained by the model (not an accuracy percentage).

Use the test-set metrics to compare models. Do not claim a model is production-ready based on this synthetic dataset.

## Suggested improvements

1. Replace the synthetic data with a properly licensed real dataset.
2. Check data quality, missing values, outliers and leakage.
3. Add cross-validation and hyperparameter tuning.
4. Add model explainability (for example, permutation importance or SHAP).
5. Add tests, model versioning and input validation.
6. Evaluate fairness and compliance before any real insurance use.

## Git commands

```powershell
git add .
git commit -m "Add health insurance premium prediction project"
git push
```
