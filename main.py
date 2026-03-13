import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

print("Wine Quality Prediction Project")

# Example dummy dataset
data = {
    "alcohol": [10.1, 9.5, 11.0, 10.8],
    "sugar": [1.9, 2.3, 1.5, 2.0],
    "quality": [5, 6, 7, 6]
}

df = pd.DataFrame(data)

X = df[["alcohol", "sugar"]]
y = df["quality"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier()
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)

print("Model Accuracy:", accuracy)
