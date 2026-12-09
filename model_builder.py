import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from data_loader import load_modern_international_data
import warnings

# Suppress minor scikit-learn warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Chronological split: train on everything before this date, test on
# everything on or after it. A random split would let a 2008 test match
# use team strengths computed from 2022 training matches (look-ahead bias).
TEST_START = pd.Timestamp("2022-01-01")

def get_model_data():
    df = load_modern_international_data()
    
    # Base features
    df['home_team_win'] = (df['home_score'] > df['away_score']).astype(int)
    df['away_team_win'] = (df['away_score'] > df['home_score']).astype(int)
    df['home_advantage'] = (~df['neutral']).astype(int)
    df = df.dropna()
    
    df = df.sort_values('date')
    cols = ['home_team', 'away_team', 'home_advantage', 'home_team_win', 'away_team_win']
    train_mask = df['date'] < TEST_START

    # Split by time BEFORE calculating strength, so neither the strength
    # features nor the model ever see a match from the test period.
    X_train_raw, X_test_raw = df.loc[train_mask, cols], df.loc[~train_mask, cols]
    y_train, y_test = df.loc[train_mask, 'home_team_win'], df.loc[~train_mask, 'home_team_win']
    
    # Compute strength rates ONLY from training data
    home_win_rates = X_train_raw.groupby('home_team')['home_team_win'].mean()
    away_win_rates = X_train_raw.groupby('away_team')['away_team_win'].mean()
    global_mean = home_win_rates.mean()
    
    X_train_raw = X_train_raw.copy()
    X_test_raw  = X_test_raw.copy()
    
    # Apply strengths to train and test
    X_train_raw['home_team_strength'] = X_train_raw['home_team'].map(home_win_rates).fillna(global_mean)
    X_train_raw['away_team_strength'] = X_train_raw['away_team'].map(away_win_rates).fillna(global_mean)
    X_test_raw['home_team_strength']  = X_test_raw['home_team'].map(home_win_rates).fillna(global_mean)
    X_test_raw['away_team_strength']  = X_test_raw['away_team'].map(away_win_rates).fillna(global_mean)
    
    FEATURES = ['home_advantage', 'home_team_strength', 'away_team_strength']
    X_train = X_train_raw[FEATURES]
    X_test  = X_test_raw[FEATURES]
    
    return X_train, X_test, y_train, y_test, home_win_rates, away_win_rates, global_mean

def predict_match(model, home_team, away_team, home_win_rates, away_win_rates, global_mean, neutral_venue=True):
    print(f"\n--- MATCH PREDICTION: {home_team} vs {away_team} ---")
    
    # ✅ FIX: Clean dictionary lookup instead of fragile iloc
    home_strength = home_win_rates.get(home_team, global_mean)
    away_strength = away_win_rates.get(away_team, global_mean)
    home_adv = 0 if neutral_venue else 1
    
    match_data = pd.DataFrame({
        'home_advantage': [home_adv],
        'home_team_strength': [home_strength],
        'away_team_strength': [away_strength]
    })
    
    probabilities = model.predict_proba(match_data)[0]
    print(f"Chance of {home_team} winning: {probabilities[1] * 100:.1f}%")
    print(f"Chance of {away_team} winning (or Draw): {probabilities[0] * 100:.1f}%")

def run_pipeline():
    X_train, X_test, y_train, y_test, home_win_rates, away_win_rates, global_mean = get_model_data()
    
    model = LogisticRegression()
    model.fit(X_train, y_train)
    
    # ✅ FIX: Accuracy is now printed!
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    baseline = max(y_test.mean(), 1 - y_test.mean())
    print(f"\nTrain: {len(y_train)} matches before {TEST_START.date()} | "
          f"Test: {len(y_test)} matches from {TEST_START.date()} on")
    print(f"✅ Model Accuracy on Chronological Test Set: {accuracy * 100:.2f}%")
    print(f"   Majority-class baseline (always pick the more common outcome): {baseline * 100:.2f}%")
    
    predict_match(model, "Argentina", "France", home_win_rates, away_win_rates, global_mean, neutral_venue=True)
    predict_match(model, "Brazil", "Bolivia", home_win_rates, away_win_rates, global_mean, neutral_venue=False)

if __name__ == "__main__":
    run_pipeline()