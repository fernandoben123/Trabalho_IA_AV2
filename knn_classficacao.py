import numpy as np 
import math

class KNN:
    def __init__(self, k=5, task="classification", metric="euclidean"):
        self.k = k
        self.task = task
        self.metric = metric

    def fit(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train

    def calculate_predict(self, x):
        x = np.array(x)

        if self.metric == "euclidean":
            distances = np.sqrt(np.sum((self.X_train - x) ** 2, axis=1))
        elif self.metric == "manhattan":
            distances = np.sum(np.abs(self.X_train - x), axis=1)
        else:
            raise ValueError("Metric must be 'euclidean' or 'manhattan'")

        k_indices = np.argsort(distances)[:self.k]
        k_nearest_labels = self.y_train[k_indices]

        if self.task == "classification":
            unique, counts = np.unique(k_nearest_labels, return_counts=True)
            return unique[np.argmax(counts)]
        else:
            return np.mean(k_nearest_labels)

    def predict(self, X_test):
        return np.array([self.calculate_predict(x) for x in X_test])


def load_dataset(path):
    X_list = []
    y_list = []

    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split(",")

            X_list.append([float(x) for x in parts[:-1]])
            y_list.append(parts[-1])

    X = np.array(X_list, dtype=float)
    y = np.array(y_list)

    y = (y == "P").astype(int)

    return X, y



def train_test_split(X, y, test_size=0.3, random_state=42):
    if random_state is not None:
        np.random.seed(random_state)

    n_samples = len(X)
    indices = np.random.permutation(n_samples)
    n_test = math.ceil(n_samples * test_size)

    test_indices = indices[:n_test]
    train_indices = indices[n_test:]

    if X.ndim == 1:
        X_train, X_test = X[train_indices], X[test_indices]
    else:
        X_train, X_test = X[train_indices, :], X[test_indices, :]

    y_train, y_test = y[train_indices], y[test_indices]

    return X_train, X_test, y_train, y_test


X, y = load_dataset("dataset1.csv")

X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

modelo = KNN(k=7, task="classification", metric="euclidean")
modelo.fit(X_train, y_train)

y_pred = modelo.predict(X_test)

print("Dados previstos:", y_pred)
print("Dados reais:", y_test)


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def precision(y_true, y_pred):
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    return tp / (tp + fp + 1e-9)


def recall(y_true, y_pred):
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    return tp / (tp + fn + 1e-9)


def f1_score(y_true, y_pred):
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    return 2 * (p * r) / (p + r + 1e-9)


acc = accuracy(y_test, y_pred)
prec = precision(y_test, y_pred)
rec = recall(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n=== MÉTRICAS ===")
print(f"Acurácia: {acc:.4f}")
print(f"Precisão: {prec:.4f}")
print(f"Recall:   {rec:.4f}")
print(f"F1-score: {f1:.4f}")