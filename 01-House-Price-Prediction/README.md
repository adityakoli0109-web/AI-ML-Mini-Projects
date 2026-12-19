# 🏡 California House Price Prediction

A Machine Learning project that predicts estimated California house values using the California Housing dataset and a trained Scikit-learn model.

## 📌 Project Overview

This project uses Machine Learning to estimate house values based on selected housing and location details.

The application provides a simple, interactive interface built using Streamlit.

## 🚀 Features

- Predict estimated house values.
- Select a California city.
- Enter median income and house age.
- Use a trained Machine Learning model.
- Simple and user-friendly Streamlit interface.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib
- Matplotlib

## 📂 Project Structure

```text
01-House-Price-Prediction/
│
├── app/
│   └── app.py
│
├── dataset/
│
├── models/
│   └── house_price_model.pkl
│
├── notebooks/
│
├── src/
│
├── requirements.txt
└── README.md
```

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

### 2. Navigate to the project folder

```bash
cd 01-House-Price-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv myenv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\myenv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

```bash
streamlit run app/app.py
```

The application will open in your browser.

## 🤖 Machine Learning Model

The project uses the California Housing dataset and a trained Scikit-learn Pipeline.

The model uses housing-related features such as:

- Median income
- House age
- Average rooms
- Average bedrooms
- Population
- Average occupancy
- Latitude and longitude

The application simplifies user input by using a city selection and predefined assumptions for other features.

## ⚠️ Disclaimer

The prediction is an approximate estimate based on census-area housing data. It does not represent the actual market value of an individual property. Some input features are based on assumptions.

## 👨‍💻 Author

**Aditya Koli**

AI/ML Developer

GitHub: https://github.com/adityakoli0109-web

---

⭐ If you find this project interesting, consider giving the repository a star!