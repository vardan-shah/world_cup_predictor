import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from data_loader import load_modern_international_data
import warnings

# Suppress minor scikit-learn warnings for clean terminal output
warnings.filterwarnings("ignore", category=UserWarning)

def engineer_features():
    df = load_modern_international_data()
    
    df['home_team_win'] = (df['home_score'] > df['away_score']).astype(int)
    df['home_advantage'] = (~df['neutral']).astype(int)
    
    home_win_rates = df.groupby('home_team')['home_team_win'].mean()
    df['home_team_strength'] = df['home_team'].map(home_win_rates)
    
    df['away_team_win'] = (df['away_score'] > df['home_score']).astype(int)
    away_win_rates = df.groupby('away_team')['away_team_win'].mean()
    df['away_team_strength'] = df['away_team'].map(away_win_rates)
    
    df = df.dropna()
    return df

def predict_match(model, df, home_team, away_team, neutral_venue=True):
    print(f"\n--- MATCH PREDICTION: {home_team} vs {away_team} ---")
    
    try:
        # 1. Look up the historical strengths of the requested teams
        home_strength = df[df['home_team'] == home_team]['home_team_strength'].iloc[0]
        away_strength = df[df['away_team'] == away_team]['away_team_strength'].iloc[0]
        
        # 2. Determine home advantage (0 if neutral venue like a World Cup, 1 if home stadium)
        home_adv = 0 if neutral_venue else 1
        
        # 3. Create the exact DataFrame structure the model expects
        match_data = pd.DataFrame({
            'home_advantage': [home_adv],
            'home_team_strength': [home_strength],
            'away_team_strength': [away_strength]
        })
        
        # 4. Get the exact probabilities
        probabilities = model.predict_proba(match_data)[0]
        win_prob = probabilities[1] * 100
        loss_draw_prob = probabilities[0] * 100
        
        print(f"Chance of {home_team} winning: {win_prob:.1f}%")
        print(f"Chance of {away_team} winning (or Draw): {loss_draw_prob:.1f}%")
        
    except IndexError:
        print("Error: One or both of these teams do not have enough historical data.")

def run_pipeline():
    # Train the model
    df = engineer_features()
    X = df[['home_advantage', 'home_team_strength', 'away_team_strength']]
    y = df['home_team_win']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LogisticRegression()
    model.fit(X_train, y_train)
    
    # Run a test prediction for a massive World Cup matchup!
    predict_match(model, df, "Argentina", "France", neutral_venue=True)
    predict_match(model, df, "Brazil", "Bolivia", neutral_venue=False)

if __name__ == "__main__":
    run_pipeline()