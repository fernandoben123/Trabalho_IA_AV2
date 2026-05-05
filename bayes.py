import numpy as np
import math

def load_dataset(path):
    X_list = []
    y_list = []

    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split(",")

            X_list.append([float(x) for x in parts[:-1]])
            y_list.append(parts[-1])

    X = np.array(X_list, dtype=float)
    y = (np.array(y_list) == "P").astype(int)  # P = 1, N = 0

    return X, y


def train_test_split(X, y, test_size=0.3, random_state=42):
    if random_state is not None:
        np.random.seed(random_state)

    n_samples = len(X)
    indices = np.random.permutation(n_samples)

    n_test = math.ceil(n_samples * test_size)

    test_indices = indices[:n_test]
    train_indices = indices[n_test:]

    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]

    return X_train, X_test, y_train, y_test


class NaiveBayes:
    def __init__(self, mode="univariate"):
        self.mode = mode

    def fit(self, X_train, y_train):
        n_samples, n_features = X_train.shape
        self._classes = np.unique(y_train)
        n_classes = len(self._classes)

        self._mean = np.zeros((n_classes, n_features))
        self._var = np.zeros((n_classes, n_features))
        self._priors = np.zeros(n_classes)
        self._cov = []

        for idx, c in enumerate(self._classes):
            X_c = X_train[y_train == c]

            self._mean[idx, :] = X_c.mean(axis=0)
            self._priors[idx] = X_c.shape[0] / n_samples

            if self.mode == "univariate":
                self._var[idx, :] = X_c.var(axis=0) + 1e-9
            else:
                cov_matrix = np.cov(X_c, rowvar=False) + np.eye(n_features) * 1e-9
                self._cov.append(cov_matrix)

    def _pdf_univariate(self, class_idx, x):
        mean = self._mean[class_idx]
        var = self._var[class_idx]

        numerator = np.exp(-((x - mean) ** 2) / (2 * var))
        denominator = np.sqrt(2 * np.pi * var)

        return numerator / denominator

    def _pdf_multivariate(self, class_idx, x):
        mean = self._mean[class_idx]
        cov = self._cov[class_idx]

        size = len(x)
        det = np.linalg.det(cov)
        inv = np.linalg.pinv(cov)

        x_mu = x - mean
        exponent = -0.5 * (x_mu.T @ inv @ x_mu)

        return np.exp(exponent) / (np.sqrt((2 * np.pi) ** size * det) + 1e-9)

    def _predict(self, x):
        posteriors = []

        for idx, c in enumerate(self._classes):
            prior = np.log(self._priors[idx] + 1e-9)

            if self.mode == "univariate":
                likelihood = np.sum(np.log(self._pdf_univariate(idx, x) + 1e-9))
            else:
                likelihood = np.log(self._pdf_multivariate(idx, x) + 1e-9)

            posteriors.append(prior + likelihood)

        return self._classes[np.argmax(posteriors)]

    def predict(self, X_test):
        return np.array([self._predict(x) for x in X_test])


X, y = load_dataset("dataset1.csv")


X_train, X_test, y_train, y_test = train_test_split(X, y)


nb = NaiveBayes(mode="univariate")
nb.fit(X_train, y_train)


y_pred = nb.predict(X_test)

print("Previsões:", y_pred)
print("Reais:", y_test)