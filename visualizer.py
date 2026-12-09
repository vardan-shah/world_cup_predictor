import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from model_builder import get_model_data

def plot_model_brain():
    print("Fetching data and training model for visualization...")
    # Grab the clean training data
    X_train, _, y_train, _, _, _, _ = get_model_data()
    
    model = LogisticRegression()
    model.fit(X_train, y_train)
    
    weights = model.coef_[0]
    features = X_train.columns
    
    # Readable labels attached to each row, so they stay correct after sorting
    # (hard-coded tick labels silently mislabel bars if the order changes).
    labels = {
        'home_team_strength': 'Home Team Strength',
        'away_team_strength': 'Away Team Strength',
        'home_advantage': 'Home Advantage',
    }
    importance_df = pd.DataFrame({'Feature': [labels.get(f, f) for f in features], 'Weight': weights})
    importance_df = importance_df.sort_values(by='Weight', ascending=False)
    
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(x='Weight', y='Feature', data=importance_df, hue='Feature', palette='viridis', legend=False)
    
    plt.title('What Drives a Match Outcome? (Logistic Regression Weights)', fontsize=16, fontweight='bold')
    plt.xlabel('Impact on Winning Probability', fontsize=12)
    plt.ylabel('')
    
    plt.tight_layout()
    plt.savefig('model_brain.png', dpi=300)
    print("\n✅ Success! Visualization saved as 'model_brain.png'")
    
    plt.show()

if __name__ == "__main__":
    plot_model_brain()