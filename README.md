# CSC 603 — Assignment 3: Customer Purchase Prediction (Flask)

**Name:** Ebrahim Alatawi **ID:** 461000482
University of Tabuk — CSC603 Machine Learning, Fall 2026

A web application that predicts whether a customer will purchase a product from **Gender**, **Age** and
**Estimated Salary**, using one of three previously trained and saved models: **Random Forest**,
**Decision Tree** or **Neural Network**. The frontend is HTML/CSS and the backend is Flask.

## Project structure

```
├── train_models.ipynb        Task 1: preprocessing, training, evaluation, saving (with outputs)
├── data/
│   └── Social_Network_Ads.csv
├── models/
│   ├── random_forest.pkl     saved Random Forest
│   ├── decision_tree.pkl     saved Decision Tree
│   ├── neural_network.pkl    saved Neural Network (MLPClassifier)
│   ├── scaler.pkl            saved StandardScaler (preprocessing)
│   └── metadata.json         feature order, gender encoding, test accuracy
├── app.py                    Task 2: Flask backend
├── templates/index.html      HTML frontend (form, radio buttons, Predict button)
├── static/style.css          styling
├── screenshots/              the app working with each of the three models
└── requirements.txt
```

## Results (test set, 100 customers)

| Model | Test accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Random Forest | 0.90 | 0.842 | 0.889 | 0.865 |
| Decision Tree | 0.89 | 0.821 | 0.889 | 0.853 |
| Neural Network | 0.90 | 0.842 | 0.889 | 0.865 |

Preprocessing: `User ID` removed, Gender encoded (Female = 0, Male = 1), 75/25 stratified split
(`random_state=42`), `StandardScaler` fitted on the training set. The web app applies the same encoding
and the same saved scaler before predicting.

## How to run

1. Install Python 3.10 or later.
2. Open a terminal in this folder and create a virtual environment (optional but recommended):
   * Windows: `python -m venv venv` then `venv\Scripts\activate`
   * macOS / Linux: `python3 -m venv venv` then `source venv/bin/activate`
3. Install the packages: `pip install -r requirements.txt`
4. Start the app: `python app.py`
5. Open <http://127.0.0.1:5000> in a browser, enter Gender, Age and Estimated Salary, choose a model and
   press **Predict**. The page shows **Will Purchase** or **Will Not Purchase**.

The saved models are already included. To retrain them, open `train_models.ipynb` and run all cells
(it overwrites the files in `models/`).

## Screenshots

| Random Forest | Decision Tree | Neural Network |
|---|---|---|
| ![](screenshots/1_random_forest.png) | ![](screenshots/2_decision_tree.png) | ![](screenshots/3_neural_network.png) |

## Dataset

Social Network Ads dataset (400 customers): `Social_Network_Ads.csv`, downloaded from GitHub
(<https://github.com/shivang98/Social-Network-ads-Boost>).

---
AI tools were used in this assignment with the instructor's permission.
