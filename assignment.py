import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the Datasets
# Ensure these filenames match exactly what you have on your computer
sentiment_df = pd.read_csv('fear_greed_index.csv') 
trader_df = pd.read_csv('historical_data.csv') 

# 2. Preprocessing & Data Cleaning
# Fix: Use lowercase 'date' to match the actual CSV column name
sentiment_df['date'] = pd.to_datetime(sentiment_df['date'])

# Fix: Use 'Timestamp IST' as the time column for the trader data
# We use dayfirst=True because the format is DD-MM-YYYY
trader_df['temp_time'] = pd.to_datetime(trader_df['Timestamp IST'], dayfirst=True)

# Extract the date to match sentiment data
trader_df['date'] = trader_df['temp_time'].dt.normalize()

# 3. Merge the datasets on the Date column
df = pd.merge(trader_df, sentiment_df, on='date', how='inner')

# 4. Exploratory Data Analysis (EDA)
# We use the exact column names: 'classification', 'Closed PnL', and 'Size USD'
performance_summary = df.groupby('classification').agg({
    'Closed PnL': ['mean', 'sum', 'count'],
    'Size USD': 'mean'
}).reset_index()

# 5. Insight Generation: Win Rate by Sentiment
df['is_win'] = df['Closed PnL'] > 0
win_rate = df.groupby('classification')['is_win'].mean() * 100

# 6. Visualization
plt.figure(figsize=(12, 6))
# Plotting average profit per sentiment category
sns.barplot(
    x='classification', 
    y='Closed PnL', 
    data=df, 
    estimator='mean', 
    order=['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
)
plt.title('Average Trader Profit (PnL) by Market Sentiment')
plt.ylabel('Average Profit/Loss (USD)')
plt.xlabel('Market Sentiment (Fear/Greed Index)')
plt.xticks(rotation=45)
plt.tight_layout()

# Save the plot to a file
plt.savefig('pnl_analysis_result.png')

# Print results to the console
print("--- Analysis Complete ---")
print("\nPerformance Summary by Sentiment Category:")
print(performance_summary)
print("\nWin Rate (%) by Sentiment Category:")
print(win_rate)

# Optional: Save the merged data to a new CSV for your records
df.to_csv('final_merged_analysis.csv', index=False)
print("\nSuccess: 'pnl_analysis_result.png' and 'final_merged_analysis.csv' have been created.")