import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

df = pd.read_excel("dataset/customer.csv.xlsx", skiprows=1, header=None)

df.columns = ["CustomerID", "Age", "Income", "SpendingScore"]

df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
df["Income"] = pd.to_numeric(df["Income"], errors="coerce")
df["SpendingScore"] = pd.to_numeric(df["SpendingScore"], errors="coerce")

df = df.dropna()

print("Clean Data:")
print(df.head())


plt.scatter(df["Income"], df["SpendingScore"])
plt.title("Income vs Spending Score")
plt.xlabel("Income")
plt.ylabel("Spending Score")
plt.show()


X = df[["Income", "SpendingScore"]]

kmeans = KMeans(n_clusters=3, random_state=42)
df["Cluster"] = kmeans.fit_predict(X)


plt.scatter(
    df["Income"],
    df["SpendingScore"],
    c=df["Cluster"],
    cmap="viridis"
)

plt.title("Customer Segments")
plt.xlabel("Income")
plt.ylabel("Spending Score")
plt.show()

print(df)

print(df.groupby("Cluster")[["Income", "SpendingScore"]].mean())
def label_cluster(row):
    if row["SpendingScore"] >= 70:
        return "High Value Customer"
    elif row["SpendingScore"] >= 40:
        return "Medium Customer"
    else:
        return "Low Value Customer"

df["CustomerType"] = df.apply(label_cluster, axis=1)

print(df.head())
import seaborn as sns-

sns.countplot(x=df["CustomerType"])
plt.title("Customer Segments Count")
plt.show()
print("\nFINAL DATA:")
print(df.head(10))
plt.savefig("income_spending.png")
plt.savefig("customer_clusters.png")
plt.show()