# 🩺 Health Insurance Premium Prediction

A Machine Learning project that predicts illustrative health insurance premiums based on customer information and insurance plan details.

This project demonstrates the complete Machine Learning workflow, including data understanding, exploratory data analysis, data cleaning, feature engineering, model training, evaluation and deployment using Streamlit.

> **Disclaimer:** This project uses synthetic educational data. Predictions are illustrative estimates only and must not be considered actual insurance quotes, financial advice, medical advice or real-world underwriting decisions.

## 🚀 Live Demo

**Try the deployed application:**

[Health Insurance Premium Predictor](https://health-insurance-premium-predictors.streamlit.app/)

Explore the application by entering customer and insurance plan information to generate an estimated premium.

## 📸 Application Screenshot

![Health Insurance Premium Prediction](screenshots/app-prediction.png)

**Live Demo:** https://health-insurance-premium-predictors.streamlit.app/

## ✨ Project Features

- Exploratory Data Analysis (EDA)
- Data cleaning and preprocessing
- Feature engineering
- Machine Learning model training
- Model evaluation and comparison
- Trained model serialization using Joblib
- Interactive prediction interface using Streamlit
- Cloud deployment using Streamlit Community Cloud

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning |
| Joblib | Model serialization |
| Streamlit | Web application |
| Jupyter Notebook | Model development |
| Git & GitHub | Version control |

## 📂 Project Structure

```text
03-Health-Insurance-Premium-Prediction/
│
├── app/
│   ├── app.py
│   └── requirements.txt
│
├── dataset/
│   ├── health_insurance_premium.csv
│   └── processed/
│       ├── health_insurance_feature_engineered.csv
│       └── model_predictions.csv
│
├── models/
│   └── health_insurance_best_model_bundle.pkl
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_model_evaluation.ipynb
│
├── src/
│   └── train.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## 📊 Machine Learning Workflow

1. Data Understanding
2. Exploratory Data Analysis
3. Data Cleaning and Preprocessing
4. Feature Engineering
5. Model Training
6. Model Evaluation
7. Best Model Saving
8. Streamlit Deployment

## 📈 Model Evaluation

The project includes model evaluation and comparison using:

- **MAE:** Mean Absolute Error
- **RMSE:** Root Mean Squared Error
- **R² Score:** Measures the proportion of target variance explained by the model.

These metrics help evaluate and compare model performance.

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/adityakoli0109-web/AI-ML-Mini-Projects.git
```

### 2. Navigate to the project

```bash
cd AI-ML-Mini-Projects/03-Health-Insurance-Premium-Prediction
```

### 3. Create a virtual environment

```bash
py -3.11 -m venv .venv
```

### 4. Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

Start the Streamlit application:

```bash
streamlit run app/app.py
```

Open the local URL displayed in your terminal.

## 🌐 Deployment

The application is deployed using **Streamlit Community Cloud**.

Live Application:

https://health-insurance-premium-predictors.streamlit.app/

## 📸 Application Screenshots

Screenshots will be added here:

<!-- Add your screenshots inside a screenshots folder -->

## 🔮 Future Improvements

- Hyperparameter tuning
- Cross-validation
- Model explainability using SHAP
- Improved model validation
- Automated testing
- Model versioning
- Integration with a properly licensed real-world dataset

## 👨‍💻 Author

**Aditya Koli**

- GitHub: [adityakoli0109-web](https://github.com/adityakoli0109-web)
- Project Repository: [AI-ML-Mini-Projects](https://github.com/adityakoli0109-web/AI-ML-Mini-Projects)
- Live Demo: [Health Insurance Premium Predictor](https://health-insurance-premium-predictors.streamlit.app/)

---

⭐ If you find this project useful, consider giving the repository a star.

**Built as a Machine Learning learning project.**
