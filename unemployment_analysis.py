import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("Unemployment_Rate_upto_11_2020.csv")

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# -----------------------------
# Basic Information
# -----------------------------
print("\nFirst 5 Rows:\n")
print(df.head())

print("\nShape of Dataset:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# -----------------------------
# Data Cleaning
# -----------------------------
print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Convert Date column to datetime
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)

# -----------------------------
# Visualization 1
# Distribution of Unemployment Rate
# -----------------------------
plt.figure(figsize=(8,5))
sns.histplot(df["Estimated Unemployment Rate (%)"], bins=15, kde=True)
plt.title("Distribution of Unemployment Rate")
plt.xlabel("Unemployment Rate (%)")
plt.ylabel("Frequency")
plt.show()

# -----------------------------
# Visualization 2
# Average Unemployment by Region
# -----------------------------
plt.figure(figsize=(12,6))

avg_rate = df.groupby("Region")["Estimated Unemployment Rate (%)"].mean().sort_values()

avg_rate.plot(kind="bar")

plt.title("Average Unemployment Rate by State")
plt.xlabel("State")
plt.ylabel("Average Unemployment Rate (%)")
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()

# -----------------------------
# Visualization 3
# Monthly Unemployment Trend
# -----------------------------
monthly = df.groupby(df["Date"].dt.month)["Estimated Unemployment Rate (%)"].mean()

plt.figure(figsize=(8,5))
monthly.plot(marker="o")

plt.title("Monthly Average Unemployment Rate (2020)")
plt.xlabel("Month")
plt.ylabel("Average Unemployment Rate (%)")
plt.grid(True)
plt.show()

# -----------------------------
# Top 10 States with Highest Unemployment
# -----------------------------
top10 = avg_rate.sort_values(ascending=False).head(10)

plt.figure(figsize=(10,5))
top10.plot(kind="bar", color="red")

plt.title("Top 10 States with Highest Unemployment")
plt.xlabel("State")
plt.ylabel("Average Unemployment Rate (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# -----------------------------
# Correlation Heatmap
# -----------------------------
plt.figure(figsize=(8,6))

correlation = df.select_dtypes(include=['number']).corr()

sns.heatmap(correlation, annot=True, cmap="coolwarm", linewidths=0.5)

plt.title("Correlation Heatmap")
plt.show()


# -----------------------------
# Box Plot
# -----------------------------
plt.figure(figsize=(8,5))

sns.boxplot(x=df["Estimated Unemployment Rate (%)"])

plt.title("Box Plot of Unemployment Rate")
plt.xlabel("Unemployment Rate (%)")

plt.show()

print("\nAnalysis Completed Successfully!")
