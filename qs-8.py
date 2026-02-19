"""
Q8 - kNN Classification using 2 features
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier


# load dataset
iris_set = load_iris()
features_2d = iris_set.data[:, :2]   # sepal length, sepal width
targets = iris_set.target

k_list = [1, 3, 5, 10]

# mesh grid creation
step_size = 0.02
x_min, x_max = features_2d[:, 0].min() - 1, features_2d[:, 0].max() + 1
y_min, y_max = features_2d[:, 1].min() - 1, features_2d[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, step_size),
    np.arange(y_min, y_max, step_size)
)

for k_num in k_list:
    knn_clf = KNeighborsClassifier(n_neighbors=k_num)
    knn_clf.fit(features_2d, targets)

    grid_points = np.c_[xx.ravel(), yy.ravel()]
    grid_pred = knn_clf.predict(grid_points)
    grid_pred = grid_pred.reshape(xx.shape)

    plt.figure()
    plt.contourf(xx, yy, grid_pred, alpha=0.3)
    plt.scatter(features_2d[:, 0], features_2d[:, 1],
                c=targets, edgecolor='black')

    plt.title(f"kNN Boundary (k={k_num})")
    plt.xlabel("Sepal Length")
    plt.ylabel("Sepal Width")
    plt.show()


"""
k = 1:
Boundary is very sharp and irregular.
It reacts strongly to every training point.
High variance.

k = 3 or 5:
Boundary becomes smoother.
More stable predictions.

k = 10:
Very smooth separation.
Might miss small details (higher bias).
"""
