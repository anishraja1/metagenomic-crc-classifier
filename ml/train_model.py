from decision_tree import *

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import numpy as np

from typing import Callable

# Functions for model training, cross-validation, and comparison with scikit-learn
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

# Convert the feature matrix and labels into a list of observations
def parse_data(X, y=None) -> list[list[float]]:
    data = X.values.tolist()
    if y is not None:
        for row, label in zip(data, y):
            row.append(label)
    return data

# Divide observations into folds of approximately equal size
def create_folds(xs: list, n: int) -> list[list[list[float]]]:
    k, m = divmod(len(xs), n)
    return list(xs[i * k + min(i, m):(i + 1) * k + min(i + 1, m)] for i in range(n))

def train(training_data: list[list[float]]) -> Node:
    features: list[int] = [num for num in range(0, len(training_data[0]) - 1)]
    return id3(training_data, features)

# Calculate the classification error rate
def evaluate(labelled_data: list[list[float]], classification_results: list[float]) -> float:
    if len(labelled_data) != len(classification_results):
        raise ValueError("Number of observations and predictions must match.")
    if len(labelled_data) == 0:
        raise ValueError("Dataset cannot be empty.")
    incorrect_predictions: int = 0
    total_observations: int = len(labelled_data)
    for observation, classification in zip(labelled_data, classification_results):
        if observation[-1] != classification:
            incorrect_predictions += 1
    error_rate: float = incorrect_predictions / total_observations
    return error_rate

# Perform stratified 10-fold cross-validation
def cross_validate(data: list[list[float]], trainer: Callable, classifier: Callable, predictor: Callable) -> tuple[list[float], list[float], list[float]]:
    random.seed(496)
    # Separate and shuffle samples by disease label to preserve class balance across folds
    healthy_data = [row for row in data if row[-1] == 0]
    crc_data = [row for row in data if row[-1] == 1]
    random.shuffle(healthy_data)
    random.shuffle(crc_data)
    healthy_folds = create_folds(healthy_data, 10)
    crc_folds = create_folds(crc_data, 10)
    folds = [healthy_folds[i] + crc_folds[i] for i in range(10)]
    train_errors: list[float] = []
    test_errors: list[float] = []
    print(f"{'':<22}{'Train':>12}{'Test':>12}")
    y_actual: list[float] = []
    y_pred: list[float] = []
    y_scores: list[float] = []
    # Train on nine folds and test on the remaining fold
    for i in range(10):
        test_data = folds[i]
        training_data = [row for j, fold in enumerate(folds) if j != i for row in fold]
        model = trainer(training_data)
        train_predictions: list[float] = classifier(model, training_data)
        test_predictions: list[float] = classifier(model, test_data)
        train_error: float = evaluate(training_data, train_predictions)
        test_error: float = evaluate(test_data, test_predictions)
        train_errors.append(train_error)
        test_errors.append(test_error)
        # Collect actual labels, predictions, and prediction scores from each test fold
        y_actual.extend(row[-1] for row in test_data)
        y_pred.extend(test_predictions)
        y_scores.extend(predictor(model, test_data))
        print(f"{f'Fold {i + 1} error rate:':<22}{train_error:>12.4f}{test_error:>12.4f}")
    print(f"{'Mean =':<22}{sum(train_errors) / 10:>12.4f}{sum(test_errors) / 10:>12.4f}")
    return y_actual, y_pred, y_scores

# Calculate confusion matrix counts
def evaluation_metrics(actual: list[float], predictions: list[float]) -> dict[str, int]:
    if len(actual) != len(predictions):
        raise ValueError("List lengths must match.")
    metrics: dict[str, int] = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for value1, value2 in zip(actual, predictions):
        if value1 == 1.0 and value2 == 1.0:
            metrics["tp"] += 1
        elif value1 == 0.0 and value2 == 1.0:
            metrics["fp"] += 1
        elif value1 == 1.0 and value2 == 0.0:
            metrics["fn"] += 1
        elif value1 == 0.0 and value2 == 0.0:
            metrics["tn"] += 1
    return metrics

def bootstrap_auc_ci(actual: list[float], scores: list[float], n_bootstrap: int = 10000) -> np.ndarray:
    actual: np.ndarray = np.asarray(actual)
    scores: np.ndarray = np.asarray(scores)
    rng: np.random.Generator = np.random.default_rng(496)
    healthy = np.where(actual == 0)[0]
    crc = np.where(actual == 1)[0]
    aucs: list[float] = []
    for _ in range(n_bootstrap):
        indices = np.concatenate([
            rng.choice(healthy, len(healthy), replace=True),
            rng.choice(crc, len(crc), replace=True)
        ])
        aucs.append(roc_auc_score(actual[indices], scores[indices]))
    return np.percentile(aucs, [2.5, 97.5])

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Scikit-learn implementations for comparison with the custom models
def train_sklearn_tree(training_data):
    X = [row[:-1] for row in training_data]
    y = [row[-1] for row in training_data]

    model = DecisionTreeClassifier(
        criterion="entropy",
        random_state=496
    )
    return model.fit(X, y)

def train_sklearn_forest(training_data, max_depth = None, min_samples_leaf = 1, 
                         max_features = "sqrt", min_prevalence = 0.0, n_estimators=100):
    X = np.array([row[:-1] for row in training_data])
    y = [row[-1] for row in training_data]

    # Feature filtering based on prevalence of species
    mask = (X > 0).mean(axis=0) >= min_prevalence
    X = X[:, mask]

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        criterion="entropy",
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        bootstrap=True,
        random_state=496
    )
    model.fit(X, y)
    return model, mask

def classify_sklearn_tree(model, observations):
    X = [row[:-1] for row in observations]
    return model.predict(X).tolist()

def classify_sklearn_forest(trained_model, observations):
    model, mask = trained_model
    X = np.array([row[:-1] for row in observations])
    # Apply the feature filter determined during training
    X = X[:, mask]
    return model.predict(X).tolist()

def predict_probability_sklearn_forest(trained_model, observations):
    model, mask = trained_model
    X = np.array([row[:-1] for row in observations])
    X = X[:, mask]
    return model.predict_proba(X)[:, 1].tolist()