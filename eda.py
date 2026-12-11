import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# Load Dataset
df = pd.read_csv("Titanic.csv")

print("========== DATASET OVERVIEW ==========")
print(df.head())

print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== DATASET INFORMATION ==========")
df.info()

print("\n========== SUMMARY STATISTICS ==========")
print(df.describe())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# Histogram
df.hist(figsize=(12, 10))
plt.suptitle("Histograms of Titanic Dataset")
plt.tight_layout()
plt.savefig("histograms.png")
plt.show()

# Boxplot
plt.figure(figsize=(8, 5))
sns.boxplot(x=df["Fare"])
plt.title("Fare Boxplot")
plt.savefig("fare_boxplot.png")
plt.show()

# Correlation Matrix
numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(10, 7))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.savefig("correlation_matrix.png")
plt.show()

# Interactive Plotly Chart
fig = px.histogram(df, x="Age", color="Survived",
                   title="Age Distribution by Survival")
fig.write_html("age_distribution.html")
fig.show()

print("\nEDA COMPLETED SUCCESSFULLY!")