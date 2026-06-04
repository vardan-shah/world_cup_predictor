import pandas as pd

def load_modern_international_data():
    print("Fetching the full historical dataset...")
    url = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
    df = pd.read_csv(url)
    
    # 1. Convert dates and filter from 2006 onwards (The Messi/Ronaldo Era)
    df['date'] = pd.to_datetime(df['date'])
    modern_df = df[df['date'].dt.year >= 2006]
    
    # 2. Drop Friendly matches to ensure high competitive intensity
    modern_df = modern_df[modern_df['tournament'] != 'Friendly']
    
    # 3. Drop any rows that might have missing data (Data Hygiene)
    clean_df = modern_df.dropna()
    
    # 4. Show the first 5 matches to verify it worked
    print("\n--- First 5 Cleaned Matches ---")
    print(clean_df[['date', 'home_team', 'away_team', 'tournament']].head())
    
    # 5. Output the final training count
    total_matches = len(clean_df)
    print(f"\nFinal cleaned matches loaded for training: {total_matches}")
    
    return clean_df

if __name__ == "__main__":
    load_modern_international_data()