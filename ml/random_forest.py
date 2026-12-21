from decision_tree import *

from sklearn.metrics import roc_auc_score
from typing import TypeAlias
from statistics import mode
import random

Forest: TypeAlias = list[Node]

# Random Forest implementation using bootstrap sampling and majority voting
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

def bootstrap_sample(data: list[list[float]]) -> list[list[float]]:
    return random.choices(data, k=len(data))

def train_forest(training_data: list[list[float]], num_trees: int = 100, min_samples_leaf: int = 1) -> Forest:
    features: list[int] = [i for i in range(len(training_data[0]) - 1)]
    forest: Forest = []
    for _ in range(num_trees):
        sample = bootstrap_sample(training_data)
        tree: Node = id3(sample, features, min_samples_leaf, True)
        forest.append(tree)
    return forest

def collect_votes(classifications: list[list[float]], index: int) -> list[float]:
    return [classification[index] for classification in classifications]

def majority_voting(classifications: list[list[float]]) -> list[float]:
    best_votes: list[float] = []
    for index in range(len(classifications[0])):
        votes = collect_votes(classifications, index)
        best_votes.append(mode(votes))
    return best_votes

def classify_trees(forest: Forest, observations: list[list[float]]) -> list[list[float]]:
    return [classify(tree, observations) for tree in forest]

def classify_forest(forest: Forest, observations: list[list[float]]) -> list[float]:
    return majority_voting(classify_trees(forest, observations))

# Calculate the proportion of trees predicting CRC
def predict_probability_forest(forest: Forest, observations: list[list[float]]) -> list[float]:
    classifications = classify_trees(forest, observations)
    probabilities: list[float] = []
    for index in range(len(observations)):
        votes = collect_votes(classifications, index)
        probabilities.append(sum(votes) / len(forest))
    return probabilities

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

# Measure feature importance based on the decrease in ROC-AUC after shuffling each feature
def permutation_importance_forest(forest: Forest, data: list[list[float]]) -> list[float]:
    rng = random.Random(496)
    actual = [row[-1] for row in data]
    scores = predict_probability_forest(forest, data)
    baseline = roc_auc_score(actual, scores)
    importances: list[float] = []
    for index in range(len(data[0]) - 1):
        shuffled_data = [row.copy() for row in data]
        values = [row[index] for row in data]
        rng.shuffle(values)
        for row, value in zip(shuffled_data, values):
            row[index] = value
        scores = predict_probability_forest(forest, shuffled_data)
        importance = baseline - roc_auc_score(actual, scores)
        importances.append(importance)
    return importances