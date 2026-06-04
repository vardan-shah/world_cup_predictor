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

## 📊 Results & Insights
The trained Logistic Regression model achieves an accuracy of **~72%** on a blind test set. 

By analyzing the model's coefficients (weights), we can mathematically prove that historical team strength heavily dictates the outcome, while stadium advantage plays a surprisingly minor role. 

![Model Brain Visualization](model_brain.png)

## 🚀 How to Run Locally
1. Clone the repository:
   ```bash
   git clone [https://github.com/your-username/world_cup_predictor.git](https://github.com/vardan-shah/world_cup_predictor.git)
2. Create and activate a virtual environment:
    python -m venv venv
source venv/Scripts/activate  # (On Windows use: venv\Scripts\activate)
3. Install dependencies:
    pip install -r requirements.txt
4. Run the prediction pipeline:
    python model_builder.py
5. View the feature importance visualization:
    python visualizer.py
