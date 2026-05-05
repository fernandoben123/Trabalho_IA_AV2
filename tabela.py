import math
import time
import numpy as np

EPSILON = 1e-9
DATASET_PATH = "dataset1.csv"

def load_dataset(path):
    X_list = []
    y_list = []

    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            X_list.append([float(x) for x in parts[:-1]])
            y_list.append(parts[-1])

    X = np.array(X_list, dtype=float)
    y = (np.array(y_list) == "P").astype(int)
    return X, y

X, y = load_dataset(DATASET_PATH)

X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)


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


def kfold_split(X, y, k=5, seed=42):
    np.random.seed(seed)
    idx = np.random.permutation(len(X))
    folds = np.array_split(idx, k)

    for i in range(k):
        test_idx = folds[i]
        train_idx = np.hstack([folds[j] for j in range(k) if j != i])
        yield X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def precision(y_true, y_pred):
    classes = np.unique(y_true)
    res = []

    for c in classes:
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        res.append(tp / (tp + fp) if tp + fp != 0 else 0)

    return np.mean(res)


def f1_score_manual(y_true, y_pred):
    classes = np.unique(y_true)
    res = []

    for c in classes:
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))

        p = tp / (tp + fp) if tp + fp != 0 else 0
        r = tp / (tp + fn) if tp + fn != 0 else 0
        res.append(2 * p * r / (p + r) if (p + r) != 0 else 0)

    return np.mean(res)


class KNN:
    def __init__(self, k=5, task="classification", metric="euclidean"):
        self.k = k
        self.task = task
        self.metric = metric

    def fit(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train
        self.classes_ = np.unique(y_train)

    def _pairwise_distances(self, X_batch):
        if self.metric == "euclidean":
            diff = X_batch[:, np.newaxis, :] - self.X_train[np.newaxis, :, :]
            return np.sqrt(np.sum(diff ** 2, axis=2))
        if self.metric == "manhattan":
            diff = np.abs(X_batch[:, np.newaxis, :] - self.X_train[np.newaxis, :, :])
            return np.sum(diff, axis=2)
        raise ValueError("Metric must be 'euclidean' or 'manhattan'")

    def predict(self, X_test):
        if self.k > len(self.X_train):
            raise ValueError("k cannot be greater than the number of training samples")

        batch_size = 256
        predictions = []

        for start in range(0, len(X_test), batch_size):
            X_batch = X_test[start:start + batch_size]
            distances = self._pairwise_distances(X_batch)
            k_indices = np.argpartition(distances, self.k - 1, axis=1)[:, :self.k]
            neighbor_labels = self.y_train[k_indices]

            if np.array_equal(self.classes_, np.array([0, 1])):
                batch_predictions = (neighbor_labels.mean(axis=1) >= 0.5).astype(int)
            else:
                batch_predictions = np.array([
                    np.bincount(row).argmax() for row in neighbor_labels
                ])

            predictions.append(batch_predictions)

        return np.concatenate(predictions)


class NaiveBayes:
    def __init__(self, mode="univariate"):
        self.mode = mode

    def fit(self, X_train, y_train):
        n_samples, n_features = X_train.shape
        self._classes = np.unique(y_train)

        self._mean = np.zeros((len(self._classes), n_features))
        self._var = np.zeros((len(self._classes), n_features))
        self._priors = np.zeros(len(self._classes))
        self._cov = []

        for idx, c in enumerate(self._classes):
            X_c = X_train[y_train == c]
            self._mean[idx] = X_c.mean(axis=0)
            self._priors[idx] = len(X_c) / n_samples

            if self.mode == "univariate":
                self._var[idx] = X_c.var(axis=0) + EPSILON
            elif self.mode == "multivariate":
                cov = np.cov(X_c, rowvar=False)
                cov += np.eye(n_features) * EPSILON
                self._cov.append(cov)
            else:
                raise ValueError("Mode must be 'univariate' or 'multivariate'")

    def _pdf_uni(self, idx, x):
        mean = self._mean[idx]
        var = self._var[idx]
        return np.exp(-((x - mean) ** 2) / (2 * var)) / np.sqrt(2 * np.pi * var)

    def _pdf_multi(self, idx, x):
        mean = self._mean[idx]
        cov = self._cov[idx]

        sign, logdet = np.linalg.slogdet(cov)
        if sign <= 0:
            return EPSILON

        inv = np.linalg.pinv(cov)
        x_mu = x - mean
        exponent = -0.5 * x_mu.T @ inv @ x_mu
        norm = -0.5 * (len(x) * np.log(2 * np.pi) + logdet)
        return np.exp(norm + exponent)

    def _predict(self, x):
        posts = []

        for idx in range(len(self._classes)):
            prior = np.log(self._priors[idx])

            if self.mode == "univariate":
                likelihood = np.sum(np.log(self._pdf_uni(idx, x) + EPSILON))
            else:
                likelihood = np.log(self._pdf_multi(idx, x) + EPSILON)

            posts.append(prior + likelihood)

        return self._classes[np.argmax(posts)]

    def predict(self, X_test):
        return np.array([self._predict(x) for x in X_test])


def evaluate(model, X, y, k=5):
    accs, precs, f1s = [], [], []
    train_times, test_times = [], []

    for X_train, X_test, y_train, y_test in kfold_split(X, y, k):
        start = time.time()
        model.fit(X_train, y_train)
        train_times.append(time.time() - start)

        start = time.time()
        y_pred = model.predict(X_test)
        test_times.append(time.time() - start)

        accs.append(accuracy(y_test, y_pred))
        precs.append(precision(y_test, y_pred))
        f1s.append(f1_score_manual(y_test, y_pred))

    return (
        np.mean(accs), np.std(accs),
        np.mean(precs), np.std(precs),
        np.mean(f1s), np.std(f1s),
        np.mean(train_times), np.std(train_times),
        np.mean(test_times), np.std(test_times),
    )


models = {
    "KNN Euclidiana": KNN(k=7, metric="euclidean"),
    "KNN Manhattan": KNN(k=7, metric="manhattan"),
    "Naive Bayes Univariado": NaiveBayes(mode="univariate"),
    "Naive Bayes Multivariado": NaiveBayes(mode="multivariate"),
}

results = {}

for name, model in models.items():
    results[name] = evaluate(model, X, y)


print("\n=== RESULTADOS ===\n")
print("Classificador       | Acuracia +/- std | Precisao +/- std | F1 +/- std | Treino +/- std | Teste +/- std\n")

for name, r in results.items():
    print(
        f"{name:25} | "
        f"{r[0]:.2f} +/- {r[1]:.2f} | "
        f"{r[2]:.2f} +/- {r[3]:.2f} | "
        f"{r[4]:.2f} +/- {r[5]:.2f} | "
        f"{r[6]:.4f} +/- {r[7]:.4f} | "
        f"{r[8]:.4f} +/- {r[9]:.4f}"
    )
