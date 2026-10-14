##kroki od 1 do 3
import numpy as np
import pandas as pd
import matplotlib as mp
import sklearn as sk
from sklearn.datasets import load_iris

iris = load_iris()
X = iris.data
y = iris.target

feature_names = iris.feature_names
target_names = iris.target_names

df = pd.DataFrame(X, columns=feature_names)

df['species'] = y

print(df.head())

print("Wymiary", df.shape)

print(df['species'].value_counts())

##np.min(iris)

##krok 4
def min_max_normalize(data):
    col_min = np.min(data, axis=0)
    col_max = np.max(data, axis=0)

    normalized_data = (data - col_min) / (col_max - col_min)
    return normalized_data

X_norm = min_max_normalize(X)

print("Minimalna po normalizacji:", np.min(X_norm, axis=0))
print("Maxymalna po normalizacji:", np.max(X_norm, axis=0))


n_neurons = 3
n_features = X_norm.shape[1]  # 4

np.random.seed(42)
weights = np.random.rand(n_neurons, n_features)

##KROK 6

def euclidean_distance(x, w):
    return np.sqrt(np.sum((x - w) ** 2))


##KROK 7

def find_bmu(x, weights):
    distances = [euclidean_distance(x, w) for w in weights]
    return np.argmin(distances)

##KROK 8

def train_som(data, weights, epochs=100, initial_lr=0.1):
    n_samples = data.shape[0]

    for epoch in range(epochs):
        lr = initial_lr * (1 - epoch / epochs)

        for i in range(n_samples):
            x = data[i]

            bmu_idx = find_bmu(x, weights)

            weights[bmu_idx] += lr * (x - weights[bmu_idx])

    return weights

trained_weights = train_som(X_norm, weights, epochs=100, initial_lr=0.1)

predictions = [find_bmu(x, trained_weights) for x in X_norm]

eval_df = pd.DataFrame({'True_Class': y, 'Neuron': predictions})
print("\nRozkład klas w przypisanych neuronach:")
print(pd.crosstab(eval_df['True_Class'], eval_df['Neuron']))