# ----------------------------------------------------------------------
# Simple Machine Learning Model
# Task: Classification of Iris flower species using Logistic Regression
# Library: scikit-learn (the foundational ML library in Python)
# ----------------------------------------------------------------------

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1. Load the Dataset
# The Iris dataset is a classic "Hello World" dataset for classification.
# It contains measurements of three species of Iris flowers.
print("1. Loading the Iris dataset...")
iris = load_iris()
X = iris.data  # Features (Sepal Length, Sepal Width, Petal Length, Petal Width)
y = iris.target  # Target (Species: 0=Setosa, 1=Versicolor, 2=Virginica)

# 2. Split the Data
# Split the data into training (70%) and testing (30%) sets.
# We train the model on the training data and evaluate it on the unseen testing data.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print(f"   -> Training samples: {X_train.shape[0]}")
print(f"   -> Testing samples: {X_test.shape[0]}")


# 3. Initialize and Train the Model
# Logistic Regression is a simple, effective classification algorithm.
# The 'lbfgs' solver is often a good default for multi-class problems.
print("2. Training the Logistic Regression model...")
model = LogisticRegression(max_iter=200, random_state=42)
model.fit(X_train, y_train)
print("   -> Training complete.")


# 4. Make Predictions on the Test Set
y_pred = model.predict(X_test)


# 5. Evaluate the Model Performance
# Calculate the accuracy: the proportion of correct predictions.
accuracy = accuracy_score(y_test, y_pred)
print("\n3. Model Evaluation:")
print(f"   -> Accuracy Score: {accuracy:.4f} (This means {accuracy*100:.2f}% of test samples were correctly classified)")
print("\n   -> Detailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))


# 6. Example Prediction on New Data
# Let's use the model to predict a new, fictional flower (e.g., measurements [5.1, 3.5, 1.4, 0.2])
new_flower = np.array([[5.1, 3.5, 1.4, 0.2]])
prediction = model.predict(new_flower)
predicted_species = iris.target_names[prediction][0]

print("\n4. Making a Prediction:")
print(f"   -> Input Features: {new_flower[0]}")
print(f"   -> Predicted Species: {predicted_species}")

# ----------------------------------------------------------------------
# How to run this file:
# 1. Install dependencies: pip install scikit-learn numpy
# 2. Save the code as 'iris_classifier.py'
# 3. Run from your terminal: python iris_classifier.py
# ----------------------------------------------------------------------
