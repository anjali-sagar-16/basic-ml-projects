import pandas as pd

# ---------------- LOAD DATA ----------------
df = pd.read_csv("titanic.csv")

print("First 5 rows:")
print(df.head())

# ---------------- CLEAN DATA ----------------
df = df[["Survived", "Pclass", "Sex", "Age", "Fare"]]

df["Age"] = df["Age"].fillna(df["Age"].mean())
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

# ---------------- INPUT / OUTPUT ----------------
X = df[["Pclass", "Sex", "Age", "Fare"]]
y = df["Survived"]

# ---------------- SPLIT DATA ----------------
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# ---------------- MODELS ----------------
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

log_model = LogisticRegression()
tree_model = DecisionTreeClassifier()
rf_model = RandomForestClassifier(n_estimators=100)

# Train models
log_model.fit(X_train, y_train)
tree_model.fit(X_train, y_train)
rf_model.fit(X_train, y_train)

# ---------------- PREDICTIONS ----------------
log_pred = log_model.predict(X_test)
tree_pred = tree_model.predict(X_test)
rf_pred = rf_model.predict(X_test)

# ---------------- ACCURACY ----------------
from sklearn.metrics import accuracy_score, confusion_matrix

print("\nAccuracy Results:")
print("Logistic Regression:", accuracy_score(y_test, log_pred))
print("Decision Tree:", accuracy_score(y_test, tree_pred))
print("Random Forest:", accuracy_score(y_test, rf_pred))

# ---------------- CONFUSION MATRIX ----------------
print("\nConfusion Matrix - Logistic Regression")
print(confusion_matrix(y_test, log_pred))

print("\nConfusion Matrix - Decision Tree")
print(confusion_matrix(y_test, tree_pred))

print("\nConfusion Matrix - Random Forest")
print(confusion_matrix(y_test, rf_pred))

# ---------------- FEATURE IMPORTANCE ----------------
print("\nFeature Importance (Random Forest):")

importances = rf_model.feature_importances_
features = X.columns

for i in range(len(features)):
    print(features[i], ":", importances[i])

# ---------------- NEW PASSENGER PREDICTION ----------------
new_passenger = pd.DataFrame([[3, 0, 25, 7.25]],
                              columns=["Pclass", "Sex", "Age", "Fare"])

print("\nNew Passenger Prediction:")
print("Logistic:", log_model.predict(new_passenger))
print("Tree:", tree_model.predict(new_passenger))
print("Random Forest:", rf_model.predict(new_passenger))

import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- SURVIVAL COUNT ----------------
plt.figure()
sns.countplot(x="Survived", data=df)
plt.title("Survival Count (0 = No, 1 = Yes)")
plt.show()

# ---------------- SURVIVAL BY GENDER ----------------
plt.figure()
sns.countplot(x="Sex", hue="Survived", data=df)
plt.title("Survival by Gender")
plt.show()

# ---------------- SURVIVAL BY CLASS ----------------
plt.figure()
sns.countplot(x="Pclass", hue="Survived", data=df)
plt.title("Survival by Passenger Class")
plt.show()

# ---------------- AGE DISTRIBUTION ----------------
plt.figure()
plt.hist(df["Age"], bins=20)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.show()

# ---------------- FARE VS SURVIVAL ----------------
plt.figure()
sns.boxplot(x="Survived", y="Fare", data=df)
plt.title("Fare vs Survival")
plt.show()