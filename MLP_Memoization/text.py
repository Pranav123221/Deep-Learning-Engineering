
# ============================================================
# MLP MEMORIZATION IMPLEMENTATION
# Understanding how an MLP memorizes training data
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# ------------------------------------------------------------
# STEP 1: Generate Dataset
# ------------------------------------------------------------

X, y = make_moons(
    n_samples=150,
    noise=0.30,
    random_state=42
)

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.40,
    random_state=42
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ------------------------------------------------------------
# STEP 2: Create a High-Capacity MLP
# ------------------------------------------------------------

mlp = MLPClassifier(
    hidden_layer_sizes=(100, 100),
    activation="relu",
    solver="adam",
    alpha=0.000001,       # Very low L2 regularization
    learning_rate_init=0.01,
    max_iter=2000,
    random_state=42
)


# ------------------------------------------------------------
# STEP 3: Train the MLP
# ------------------------------------------------------------

mlp.fit(X_train, y_train)


# ------------------------------------------------------------
# STEP 4: Predictions
# ------------------------------------------------------------

train_predictions = mlp.predict(X_train)
test_predictions = mlp.predict(X_test)


# ------------------------------------------------------------
# STEP 5: Calculate Accuracy
# ------------------------------------------------------------

train_accuracy = accuracy_score(
    y_train,
    train_predictions
)

test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

print("\nTraining Accuracy:", train_accuracy)
print("Testing Accuracy:", test_accuracy)

print(
    "\nGeneralization Gap:",
    train_accuracy - test_accuracy
)


# ------------------------------------------------------------
# STEP 6: Visualize Decision Boundary
# ------------------------------------------------------------

def plot_decision_boundary(model, X, y, title):

    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300)
    )

    grid = np.c_[xx.ravel(), yy.ravel()]

    predictions = model.predict(grid)

    predictions = predictions.reshape(xx.shape)

    plt.contourf(xx, yy, predictions, alpha=0.3)
    plt.scatter(
        X[:, 0],
        X[:, 1],
        c=y,
        edgecolors="black"
    )

    plt.title(title)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.show()


plot_decision_boundary(
    mlp,
    X_train,
    y_train,
    "MLP Memorization - Training Data"
)

plot_decision_boundary(
    mlp,
    X_test,
    y_test,
    "MLP Generalization - Test Data"
)


# ------------------------------------------------------------
# STEP 7: Compare Training and Validation Loss
# ------------------------------------------------------------

plt.plot(mlp.loss_curve_)

plt.title("MLP Training Loss")
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.grid(True)
plt.show()
