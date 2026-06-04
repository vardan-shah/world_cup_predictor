import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
# We can directly import the feature engineering function you already wrote!
from model_builder import engineer_features

def plot_model_brain():
    print("Fetching data and training model for visualization...")
    df = engineer_features()
    
    X = df[['home_advantage', 'home_team_strength', 'away_team_strength']]
    y = df['home_team_win']
    
    # Train the model
    model = LogisticRegression()
    model.fit(X, y)
    
    # Extract the mathematical weights (coefficients) the model learned
    weights = model.coef_[0]
    features = X.columns
    
    # Package them into a Pandas DataFrame for easy plotting
    importance_df = pd.DataFrame({'Feature': features, 'Weight': weights})
    
    # Sort them so the biggest bar is at the top
    importance_df = importance_df.sort_values(by='Weight', ascending=False)
    
    # --- SEABORN VISUALIZATION ---
    # Set the style
    sns.set_theme(style="whitegrid")
    
    # Create the canvas
    plt.figure(figsize=(10, 6))
    
    # Draw the bar chart
    ax = sns.barplot(x='Weight', y='Feature', data=importance_df, hue='Feature', palette='viridis', legend=False)
    
    # Add titles and labels
    plt.title('What Drives a Match Outcome? (Logistic Regression Weights)', fontsize=16, fontweight='bold')
    plt.xlabel('Impact on Winning Probability', fontsize=12)
    plt.ylabel('')
    
    # Clean up the Y-axis labels to look professional
    ax.set_yticklabels(['Home Team Strength', 'Home Advantage', 'Away Team Strength'])
    
    # Save the image to your hard drive and display it
    plt.tight_layout()
    plt.savefig('model_brain.png', dpi=300)
    print("\n✅ Success! Visualization saved as 'model_brain.png'")
    
    # Open the interactive window
    plt.show()

if __name__ == "__main__":
    plot_model_brain()