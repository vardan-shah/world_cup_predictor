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
4. **Leakage-Free, Chronological Evaluation:** The model trains on matches before 1 January 2022 and is tested on every match from 2022 onwards. Team strength rates are computed *exclusively* from the training period, so no test match ever influences a feature or the model. A random split would let a 2008 test match borrow team strengths from 2022 games, which is look-ahead bias in a forecasting project.

## 📊 Results & Insights
Trained on 9,959 matches (2006–2021) and tested on 3,892 later matches (2022 onwards), the model reaches **65.2% accuracy** at predicting whether the home team wins. For context, always guessing the more common outcome scores 53.2%, so the engineered features add about 12 percentage points over that baseline. Exact counts shift slightly as the upstream dataset adds new matches.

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
This trains the model, prints the chronological test-set accuracy next to the majority-class baseline, then runs two example predictions (Argentina vs France at a neutral venue, Brazil vs Bolivia at home). Edit the `predict_match` calls at the bottom of `model_builder.py` to try other teams.

**5. View the feature importance visualization:**
```bash
python visualizer.py
```