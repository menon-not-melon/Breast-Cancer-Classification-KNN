"""Compare a from-scratch KNN with scikit-learn classifiers on breast cancer data.

Run with: python breast_cancer_classification.py

The same stratified holdout split is used for every model. Scaling is fitted on
the training partition only and is included in the measured pipeline runtimes.
"""

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

class KNNClassifier(ClassifierMixin, BaseEstimator):
    """A basic K-nearest-neighbors classifier using Euclidean distance."""
    
    def __init__(self, n_neighbors=5, chunk_size=256):
        self.n_neighbors = n_neighbors
        self.chunk_size = chunk_size
