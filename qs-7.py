"""
Q7 - Decision Tree on Iris Dataset
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


# load data
iris_obj = load_iris()
X_data = iris_obj.data
y_data = iris_obj.target

# split data
x_train, x_test, y_train, y_test = train_test_split(
    X_data, y_data, test_size=0.3, random_state=10, stratify=y_data
)

depth_options = [1, 2, 3]

print("\nDecision Tree Results\n")

for depth_value in depth_options:
    model_tree = DecisionTreeClassifier(
        max_depth=depth_value,
        random_state=10
    )

    model_tree.fit(x_train, y_train)

    train_out = model_tree.predict(x_train)
    test_out = model_tree.predict(x_test)

    train_accuracy = accuracy_score(y_train, train_out)
    test_accuracy = accuracy_score(y_test, test_out)

    print("Depth:", depth_value)
    print("Training Accuracy:", round(train_accuracy, 4))
    print("Test Accuracy:", round(test_accuracy, 4))
    print("---------------------------")


"""
Depth 1:
Very simple tree. If accuracy is lower,
this means model is underfitting.

Depth 2 and 3:
Model learns more patterns.
If training accuracy becomes much higher than test,
that would suggest overfitting.

In general, we want good test accuracy
without a large gap from training accuracy.
"""
