"""
Q9 - Model Evaluation using kNN (k=5)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize
from sklearn.multiclass import OneVsRestClassifier


# load data
iris_data = load_iris()
X_all = iris_data.data
y_all = iris_data.target

# split
x_tr, x_te, y_tr, y_te = train_test_split(
    X_all, y_all, test_size=0.3, random_state=21, stratify=y_all
)

# train kNN
knn_final = KNeighborsClassifier(n_neighbors=5)
knn_final.fit(x_tr, y_tr)

pred_test = knn_final.predict(x_te)

# confusion matrix
cm_result = confusion_matrix(y_te, pred_test)
print("Confusion Matrix:\n")
print(cm_result)

# classification report
print("\nClassification Report:\n")
print(classification_report(y_te, pred_test))


"""
Metric Explanation:

Confusion Matrix:
Shows how many samples were correctly and incorrectly predicted.

Precision:
Out of predicted class samples, how many were correct.

Recall:
Out of actual class samples, how many were found.

F1-score:
Balance between precision and recall.
"""


# ROC curve (one vs rest)
y_binary = label_binarize(y_all, classes=[0, 1, 2])
num_classes = y_binary.shape[1]

x_tr2, x_te2, y_tr2, y_te2 = train_test_split(
    X_all, y_binary, test_size=0.3, random_state=21
)

ovr_knn = OneVsRestClassifier(
    KNeighborsClassifier(n_neighbors=5)
)

ovr_knn.fit(x_tr2, y_tr2)
prob_scores = ovr_knn.predict_proba(x_te2)

for idx in range(num_classes):
    fpr, tpr, _ = roc_curve(y_te2[:, idx], prob_scores[:, idx])
    auc_value = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr)
    plt.plot([0, 1], [0, 1])
    plt.title(f"ROC Curve - Class {idx} (AUC={round(auc_value,2)})")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.show()


"""
ROC Curve:

Shows tradeoff between true positive rate and false positive rate.

AUC:
Closer to 1 means better separation.
Closer to 0.5 means random guessing.
"""
