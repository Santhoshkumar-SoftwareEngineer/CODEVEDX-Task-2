import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("titanic.csv")

# -------------------------
# First 5 Rows
# -------------------------
print("First 5 Rows:")
print(df.head())

# -------------------------
# Dataset Information
# -------------------------
print("\nDataset Information:")
print(df.info())

# -------------------------
# Statistical Summary
# -------------------------
print("\nStatistical Summary:")
print(df.describe())

# -------------------------
# Missing Values
# -------------------------
print("\nMissing Values:")
print(df.isnull().sum())

# -------------------------
# Age Distribution Histogram
# -------------------------
plt.figure(figsize=(6, 4))
plt.hist(df['Age'].dropna(), bins=20)
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.title("Age Distribution")
plt.savefig("age_distribution.png")
plt.show()

# -------------------------
# Male vs Female Passengers
# -------------------------
plt.figure(figsize=(6, 4))
sns.countplot(x='Sex', data=df)
plt.title("Male vs Female Passengers")
plt.savefig("male_vs_female.png")
plt.show()

# -------------------------
# Survival Distribution
# -------------------------
plt.figure(figsize=(6, 4))
sns.countplot(x='Survived', data=df)
plt.title("Survival Distribution")
plt.savefig("survival_distribution.png")
plt.show()

# -------------------------
# Survival by Gender
# -------------------------
plt.figure(figsize=(6, 4))
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("Survival by Gender")
plt.savefig("survival_by_gender.png")
plt.show()

# -------------------------
# Box Plot for Age (Outlier Detection)
# -------------------------
plt.figure(figsize=(6, 4))
sns.boxplot(y=df['Age'])
plt.title("Age Box Plot")
plt.savefig("age_box_plot.png")
plt.show()

# -------------------------
# Fare Distribution
# -------------------------
plt.figure(figsize=(6, 4))
plt.hist(df['Fare'], bins=20)
plt.xlabel("Fare")
plt.ylabel("Frequency")
plt.title("Fare Distribution")
plt.savefig("fare_distribution.png")
plt.show()

# -------------------------
# Correlation Heatmap
# -------------------------
numeric_df = df.select_dtypes(include=['number'])

plt.figure(figsize=(8, 6))
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.savefig("correlation_heatmap.png")
plt.show()