"""Five classical test functions; all have a global minimum value of 0."""
import numpy as np


def sphere(x):
    return np.sum(x ** 2, axis=1)


def rosenbrock(x):
    return np.sum(100 * (x[:, 1:] - x[:, :-1] ** 2) ** 2 + (x[:, :-1] - 1) ** 2, axis=1)


def rastrigin(x):
    return np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x) + 10, axis=1)


def ackley(x):
    d = x.shape[1]
    return (-20 * np.exp(-0.2 * np.sqrt(np.sum(x ** 2, axis=1) / d))
            - np.exp(np.sum(np.cos(2 * np.pi * x), axis=1) / d) + 20 + np.e)


def griewank(x):
    i = np.arange(1, x.shape[1] + 1)
    return np.sum(x ** 2, axis=1) / 4000 - np.prod(np.cos(x / np.sqrt(i)), axis=1) + 1


# name: (function, lower, upper)
FUNCTIONS = {
    "Sphere": (sphere, -100.0, 100.0),
    "Rosenbrock": (rosenbrock, -30.0, 30.0),
    "Rastrigin": (rastrigin, -5.12, 5.12),
    "Ackley": (ackley, -32.0, 32.0),
    "Griewank": (griewank, -600.0, 600.0),
}
