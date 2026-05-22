import pandas as pd
from sklearn.linear_model import LinearRegression

# dataset
data = {
    "Hours": [1, 2, 3, 4, 5],
    "Marks": [30, 40, 50, 60, 70]
}

df = pd.DataFrame(data)

# input and output
X = df[["Hours"]]
y = df["Marks"]

# model
model = LinearRegression()
model.fit(X, y)

# prediction
pred = model.predict([[6]])

print("Predicted Marks:", pred)