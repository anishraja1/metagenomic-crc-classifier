import math
from typing import TypeAlias
from copy import deepcopy
import random

# A node is either a class label or a decision node containing a feature, threshold, and children
Node: TypeAlias = float | list[int | float | dict[str, "Node | None"]]

# ID3 decision tree implementation for continuous features
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

def count_values(data: list[list[float]], feature_index: int) -> dict[float, int]:
    feature_counts: dict[float, int] = {}
    for observation in data:
        feature_counts[observation[feature_index]] = 1 + feature_counts.get(observation[feature_index], 0)
    return feature_counts

def entropy(data: list[list[float]]) -> float:
    data_length: int = len(data)
    label_counts: dict[float, int] = count_values(data, -1)
    entropy: float = 0
    for label_count in label_counts.values():
        entropy += - (label_count / data_length) * (math.log2(label_count / data_length))
    return entropy

def calculate_midpoints(feature_values: list[float]) -> list[float]:
    thresholds: list[float] = []
    for index, _ in enumerate(feature_values):
        if index + 1 == len(feature_values):
            break
        midpoint: float = (feature_values[index] + feature_values[index + 1]) / 2
        thresholds.append(midpoint)
    return thresholds

def pick_best_threshold(data: list[list[float]], feature_index: int, parent_entropy: float, thresholds: list[float], min_samples_leaf: int = 1) -> tuple[float, float | None]:
    data_length: int = len(data)
    highest_ig_threshold: tuple[float, float | None] = (0.0, None)
    for threshold in thresholds:
        left_subset: list[list[float]] = [row for row in data if row[feature_index] <= threshold]
        right_subset: list[list[float]] = [row for row in data if row[feature_index] > threshold]
        if (len(left_subset) < min_samples_leaf) or (len(right_subset) < min_samples_leaf):
            continue
        information_gain: float = parent_entropy - ((entropy(left_subset) * len(left_subset) / data_length) + (entropy(right_subset) * len(right_subset) / data_length))
        if highest_ig_threshold[0] < information_gain:
            highest_ig_threshold = (information_gain, threshold)
    return highest_ig_threshold

def information_gain(data: list[list[float]], feature_index: int, min_samples_leaf: int) -> tuple[float, float | None]:
    parent_entropy: float = entropy(data)
    feature_set: set[float] = set()
    for observation in data:
        feature_set.add(observation[feature_index])
    feature_values: list[float] = sorted(feature_set)
    thresholds: list[float] = calculate_midpoints(feature_values)
    return pick_best_threshold(data, feature_index, parent_entropy, thresholds, min_samples_leaf)

def majority_label(data: list[list[float]]) -> float:
    label_counts: dict[float, int] = count_values(data, -1)
    sorted_counts = sorted(label_counts.items(), key=lambda item: item[1], reverse=True)
    return sorted_counts[0][0]

def create_node(feature_index: int, threshold: float) -> Node:
    children: dict[str, Node | None] = {"left": None, "right": None}
    decision_node: Node = [feature_index, threshold, children]
    return decision_node

def pick_best_attribute(data: list[list[float]], feature_indices: list[int], min_samples_leaf: int = 1) -> tuple[int, float | None]:
    ig_threshold_values: dict[int, tuple[float, float | None]] = {}
    for feature_index in feature_indices:
        ig, threshold = information_gain(data, feature_index, min_samples_leaf)
        ig_threshold_values[feature_index] = (ig, threshold)
    ig_threshold_values_sorted = sorted(ig_threshold_values.items(), key=lambda item: item[1][0], reverse=True)
    return (ig_threshold_values_sorted[0][0], ig_threshold_values_sorted[0][1][1])

def id3(data: list[list[float]], feature_indices: list[int], min_samples_leaf: int = 1, random_forest: bool = False) -> Node:
    label_counts: dict[float, int] = count_values(data, -1)
    if len(label_counts) == 1:
        return next(iter(label_counts))
    if len(feature_indices) == 0:
        return majority_label(data)
    if len(data) < 2 * min_samples_leaf:
        return majority_label(data)
    # Randomly select candidate features for Random Forest training
    if random_forest:
        num_features = max(1, int(math.sqrt(len(feature_indices))))
        candidate_features = random.sample(feature_indices, num_features)
    else:
        candidate_features = feature_indices
    best_feature, threshold = pick_best_attribute(data, candidate_features)
    if threshold is None:
        return majority_label(data)
    node: Node = create_node(best_feature, threshold)
    left_subset = [row for row in data if row[best_feature] <= threshold]
    right_subset = [row for row in data if row[best_feature] > threshold]
    node[2]["left"] = id3(left_subset, feature_indices, min_samples_leaf, random_forest)
    node[2]["right"] = id3(right_subset, feature_indices, min_samples_leaf, random_forest)
    return node

def classify(tree: Node, observations: list[list[float]]) -> list[float]:
    classifications: list[float] = []
    observations = deepcopy(observations)
    for observation in observations:
        current_node: Node = tree
        while current_node != 0 and current_node != 1:
            feature_index: int = current_node[0]
            feature_value: float = observation[feature_index]
            threshold: float = current_node[1]
            if feature_value <= threshold:
                current_node = current_node[2]["left"]
            else:
                current_node = current_node[2]["right"]
        classifications.append(current_node)
    return classifications