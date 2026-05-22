import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# load dataset
df = pd.read_csv("student_data.csv")

print(df.head())

# input and output
X = df[["Hours", "Attendance", "Marks"]]
y = df["Pass"]

# split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------------- MODEL 1: Logistic Regression ----------------
log_model = LogisticRegression()
log_model.fit(X_train, y_train)
log_pred = log_model.predict(X_test)

# ---------------- MODEL 2: Decision Tree ----------------
tree_model = DecisionTreeClassifier()
tree_model.fit(X_train, y_train)
tree_pred = tree_model.predict(X_test)

# ---------------- MODEL 3: KNN ----------------
knn_model = KNeighborsClassifier(n_neighbors=3)
knn_model.fit(X_train, y_train)
knn_pred = knn_model.predict(X_test)

# ---------------- ACCURACY ----------------
print("\nAccuracy Results:")
print("Logistic Regression:", accuracy_score(y_test, log_pred))
print("Decision Tree:", accuracy_score(y_test, tree_pred))
print("KNN:", accuracy_score(y_test, knn_pred))

# ---------------- PREDICTION EXAMPLE ----------------
import pandas as pd

new_student = pd.DataFrame([[6, 75, 60]],
                           columns=["Hours", "Attendance", "Marks"])

print("\nNew Student Prediction:")
print("Logistic:", log_model.predict(new_student))
print("Tree:", tree_model.predict(new_student))
print("KNN:", knn_model.predict(new_student))

#---------------------confusion matrix---------------
from sklearn.metrics import confusion_matrix

print("Confusion Matrix - Logistic Regression")
print(confusion_matrix(y_test, log_pred))

print("\nConfusion Matrix - Decision Tree")
print(confusion_matrix(y_test, tree_pred))

print("\nConfusion Matrix - KNN")
print(confusion_matrix(y_test, knn_pred))