# ============================================
# Analyzing Data with Pandas and Visualizing Results with Matplotlib
# ============================================

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# ------------------------------
# Task 1: Load and Explore the Dataset
# ------------------------------

print("=== Loading the dataset ===")
iris_data = load_iris(as_frame=True)  # load iris dataset as pandas dataframe
df = iris_data.frame                  # convert to DataFrame

print("\nFirst 5 rows of dataset:")
print(df.head())   # show first 5 rows

print("\nDataset Info:")
print(df.info())   # structure of dataset

print("\nChecking for missing values:")
print(df.isnull().sum())   # check missing values

# Clean dataset (fill missing values if any)
df = df.fillna(0)  # in Iris, no missing, but let’s show how to fill

# ------------------------------
# Task 2: Basic Data Analysis
# ------------------------------

print("\n=== Basic Statistics ===")
print(df.describe())   # summary statistics

print("\n=== Grouping Example: Mean by Species ===")
grouped = df.groupby("target").mean()   # group by species target
print(grouped)

# Add readable species names
species_map = dict(enumerate(iris_data.target_names))
df["species"] = df["target"].map(species_map)

print("\nSample after adding species column:")
print(df.head())

# ------------------------------
# Task 3: Data Visualization
# ------------------------------

# 1. Line chart (simulate a time trend with first 30 rows of sepal length)
plt.figure(figsize=(8,5))
plt.plot(df.index[:30], df["sepal length (cm)"][:30], marker="o", label="Sepal Length")
plt.title("Line Chart: Sepal Length Trend (first 30 samples)")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar chart (average petal length per species)
plt.figure(figsize=(8,5))
df.groupby("species")["petal length (cm)"].mean().plot(kind="bar", color=["green", "blue", "orange"])
plt.title("Average Petal Length by Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram (distribution of sepal width)
plt.figure(figsize=(8,5))
plt.hist(df["sepal width (cm)"], bins=15, color="purple", edgecolor="black")
plt.title("Histogram: Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot (relationship between sepal length and petal length)
plt.figure(figsize=(8,5))
plt.scatter(df["sepal length (cm)"], df["petal length (cm)"], c=df["target"], cmap="viridis")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.colorbar(label="Species")
plt.show()

# ------------------------------
# Findings/Observations
# ------------------------------
print("\n=== Observations ===")
print("1. Setosa species generally has smaller petal lengths compared to Versicolor and Virginica.")
print("2. The distribution of sepal width shows most values are between 2.5 and 3.5 cm.")
print("3. The scatter plot reveals a clear separation of species based on petal and sepal measurements.")
print("4. The line chart (simulated trend) shows sample variations in sepal length.")

