import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create images folder
os.makedirs("images", exist_ok=True)

# Load dataset
df = pd.read_csv("data/Titanic-Dataset.csv")

# -----------------------------
# 1. Bar Chart - Passenger Class
# -----------------------------
plt.figure(figsize=(6,4))
sns.countplot(x="Pclass", data=df)
plt.title("Passenger Class Distribution")
plt.xlabel("Passenger Class")
plt.ylabel("Count")
plt.savefig("images/bar_chart.png")
plt.show()

# -----------------------------
# 2. Pie Chart - Gender
# -----------------------------
gender = df["Sex"].value_counts()

plt.figure(figsize=(6,6))
plt.pie(gender, labels=gender.index, autopct="%1.1f%%", startangle=90)
plt.title("Gender Distribution")
plt.savefig("images/pie_chart.png")
plt.show()

# -----------------------------
# 3. Histogram - Age
# -----------------------------
plt.figure(figsize=(7,5))
plt.hist(df["Age"].dropna(), bins=20)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.savefig("images/histogram.png")
plt.show()

# -----------------------------
# 4. Box Plot - Fare
# -----------------------------
plt.figure(figsize=(6,4))
sns.boxplot(y=df["Fare"])
plt.title("Fare Distribution")
plt.savefig("images/box_plot.png")
plt.show()

# -----------------------------
# 5. Scatter Plot - Age vs Fare
# -----------------------------
plt.figure(figsize=(7,5))
plt.scatter(df["Age"], df["Fare"])
plt.title("Age vs Fare")
plt.xlabel("Age")
plt.ylabel("Fare")
plt.savefig("images/scatter_plot.png")
plt.show()

# -----------------------------
# 6. Heatmap
# -----------------------------
numeric_df = df.select_dtypes(include=["number"])

plt.figure(figsize=(8,6))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("images/heatmap.png")
plt.show()

# -----------------------------
# 7. Line Chart
# -----------------------------
survival = df.groupby("Pclass")["Survived"].mean()

plt.figure(figsize=(6,4))
plt.plot(survival.index, survival.values, marker="o")
plt.title("Average Survival Rate by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Average Survival Rate")
plt.grid(True)
plt.savefig("images/line_chart.png")
plt.show()

print("Data Visualization Project Completed Successfully!")