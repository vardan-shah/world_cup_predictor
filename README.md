# 🏆 FIFA World Cup Match Predictor

## 📌 Overview
An end-to-end Machine Learning pipeline that predicts the outcome of international football matches. Built as a foundational project in data science and predictive analytics, this tool processes over 13,000 modern-era international matches to train a Logistic Regression algorithm capable of forecasting match probabilities based on engineered historical team strengths.

## ⚙️ Tech Stack
* **Language:** Python
* **Data Engineering:** Pandas, Requests
* **Machine Learning:** scikit-learn (Logistic Regression)
* **Data Visualization:** Seaborn, Matplotlib

## 🧠 Model Architecture & Feature Engineering
Rather than relying solely on home-field advantage, this model translates football concepts into mathematical proxies:
1. **Dynamic Data Ingestion:** Automatically fetches a massive open-source dataset of international matches (1872-Present) via HTTP request.
2. **Signal vs. Noise Filtering:** Filters the dataset to the modern era (2006 onwards) and drops low-stakes "Friendly" matches to ensure high competitive integrity.
3. **Feature Engineering:** Calculates historical win percentages to create `home_team_strength` and `away_team_strength` features, allowing the model to weigh the actual skill of the teams alongside the `home_advantage`.
4. **Leakage-Free Evaluation:** Team strength rates are computed *exclusively* from the training partition — never the full dataset — so the reported accuracy reflects genuine out-of-sample performance rather than a number inflated by a model that has partially seen its own answers.

## 📊 Results & Insights
The trained Logistic Regression model achieves an accuracy of **66.14%** on a held-out test set that the strength-rate calculation never had access to.

By analyzing the model's coefficients (weights), we can mathematically prove that historical team strength heavily dictates the outcome, while stadium advantage plays a surprisingly minor role.

![Model Brain Visualization](model_brain.png)

## 🚀 How to Run Locally

**1. Clone the repository:**
```bash
git clone https://github.com/vardan-shah/world_cup_predictor.git
cd world_cup_predictor
```

**2. Create and activate a virtual environment:**
```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

**3. Install dependencies:**
```bash
pip install -r requirements.txt
```

**4. Run the prediction pipeline:**
```bash
python model_builder.py
```
This trains the model, prints the honest test-set accuracy, then prompts you to enter any two team names for a live prediction (e.g. `Canada` vs `Morocco`) — venue is assumed neutral, matching a real World Cup fixture.

**5. View the feature importance visualization:**
```bash
python visualizer.py
```