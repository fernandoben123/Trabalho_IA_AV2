import numpy as np
import math

class KNN:
    def __init__(self, k=5, task="regression", metric="euclidean"):
        self.k = k
        self.task = task
        self.metric = metric

    def fit(self, X_train, y_train):  
        self.X_train = X_train
        self.y_train = y_train

    def calculate_distance(self, x1, x2):
        if self.metric == "euclidean":
            return np.sqrt(np.sum((x1 - x2) ** 2))

        elif self.metric == "manhattan":
            return np.sum(np.abs(x1 - x2))

        else:
            raise ValueError("Metric must be 'euclidean' or 'manhattan'")

    def calculate_predict(self, x):
        x = np.array(x)

        if self.metric == "euclidean":
            distances = np.sqrt(np.sum((self.X_train - x) ** 2, axis=1))
        elif self.metric == "manhattan":
            distances = np.sum(np.abs(self.X_train - x), axis=1)

        k_indices = np.argsort(distances)[:self.k]
        k_nearest_values = self.y_train[k_indices]

        return np.mean(k_nearest_values)

    def predict(self, X_test):
        predictions = [self.calculate_predict(x) for x in X_test]
        return np.array(predictions)

def train_test_split(X, y, test_size=0.3):
    n = len(X)
    idx = np.random.permutation(n)
    n_test = math.ceil(n * test_size)

    test_idx = idx[:n_test]
    train_idx = idx[n_test:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def r2_score(y_true, y_pred):
    ss_total = np.sum((y_true - np.mean(y_true)) ** 2)
    ss_res = np.sum((y_true - y_pred) ** 2)
    return 1 - ss_res / (ss_total + 1e-9)


def r2_adjusted(y_true, y_pred, p):
    n = len(y_true)
    r2 = r2_score(y_true, y_pred)
    return 1 - (1 - r2) * (n - 1) / (n - p - 1 + 1e-9)


data = np.loadtxt("winequality.csv", delimiter=",", skiprows=1)

X = data[:, :-1]
y = data[:, -1]

X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)

X_train, X_test, y_train, y_test = train_test_split(X, y)

model = KNN(k=7)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Previstos:", y_pred[:10])
print("Reais:", y_test[:10])

r2 = r2_score(y_test, y_pred)
r2_adj = r2_adjusted(y_test, y_pred, X.shape[1])

print("\n=== RESULTADOS ===")
print(f"R²: {r2:.4f}")
print(f"R² ajustado: {r2_adj:.4f}")