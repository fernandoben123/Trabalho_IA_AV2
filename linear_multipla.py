import numpy as np
import math

dados = np.loadtxt('winequality.csv', delimiter=',')

y = dados[:, -1]     
X = dados[:, :-1]    

def train_test_split(X, y, test_size=0.3, random_state=42):
    if random_state is not None:
        np.random.seed(random_state)

    if len(X) != len(y):
        raise ValueError("X e y devem ter o mesmo tamanho")

    n_samples = len(X)
    print("Amostra Quantidade", n_samples)

    indices = np.random.permutation(n_samples)
    print("Indices embaralhados", indices)

    n_test = math.ceil(n_samples * test_size)
    print("Tamanho da amostra de teste", n_test)

    test_indices = indices[:n_test]
    train_indices = indices[n_test:]

    print("Indices de Teste", test_indices)
    print("Indices de Treino", train_indices)

    if X.ndim == 1:
        X_train, X_test = X[train_indices], X[test_indices]
    else:
        X_train, X_test = X[train_indices, :], X[test_indices, :]

    y_train, y_test = y[train_indices], y[test_indices]

    return X_train, X_test, y_train, y_test


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

ones_train = np.ones((X_train.shape[0], 1))
ones_test = np.ones((X_test.shape[0], 1))

X_train = np.hstack((ones_train, X_train))
X_test = np.hstack((ones_test, X_test))


beta = np.linalg.inv(X_train.T @ X_train) @ (X_train.T @ y_train)

print("\nCoeficientes:", beta)

#predicao
y_pred = X_test @ beta

#metricas
y_mean = np.mean(y_test)

R2 = 1 - np.sum((y_test - y_pred) ** 2) / np.sum((y_test - y_mean) ** 2)
print(f"\nR2 = {R2}")

n = len(y_test)
p = X_test.shape[1] - 1

R2_ajustado = 1 - (1 - R2) * (n - 1) / (n - p - 1)
print(f"R2 ajustado = {R2_ajustado}")