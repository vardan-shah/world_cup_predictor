import pandas as pd

def load_modern_international_data():
    print("Fetching the full historical dataset...")
    url = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
    df = pd.read_csv(url)
    
    # 1. Convert dates and filter from 2006 onwards (The Messi/Ronaldo Era)
    df['date'] = pd.to_datetime(df['date'])
    # ✅ FIX: Added .copy() to prevent SettingWithCopyWarning
    modern_df = df[df['date'].dt.year >= 2006].copy()
    
    # 2. Drop Friendly matches
    modern_df = modern_df[modern_df['tournament'] != 'Friendly']
    
    # 3. Drop rows with missing data
    clean_df = modern_df.dropna()
    
    # 4. Verification
    print("\n--- First 5 Cleaned Matches ---")
    print(clean_df[['date', 'home_team', 'away_team', 'tournament']].head())
    
    total_matches = len(clean_df)
    print(f"\nFinal cleaned matches loaded for training: {total_matches}")
    
    return clean_df

if __name__ == "__main__":
    load_modern_international_data()