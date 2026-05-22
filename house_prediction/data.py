import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# load data
df = pd.read_csv("house_data.csv")

print(df.head())

# features & target
X = df[["Area", "Bedrooms", "Age"]]
y = df["Price"]

# split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# model
model = LinearRegression()
model.fit(X_train, y_train)

# predictions
y_pred = model.predict(X_test)

print("Predictions:", y_pred)

# ---------------- GRAPH (CORRECT WAY) ----------------

# simple model ONLY for visualization
X_simple = df[["Area"]]
model_simple = LinearRegression()
model_simple.fit(X_simple, y)

# sort for smooth line
sorted_df = df.sort_values("Area")

# plot
plt.scatter(df["Area"], df["Price"], label="Actual Data")
plt.plot(sorted_df["Area"], model_simple.predict(sorted_df[["Area"]]), color="red", label="Best Fit Line")

plt.xlabel("Area")
plt.ylabel("Price")
plt.title("Area vs Price")
plt.legend()

plt.show()