import numpy as np

def bad_numerical_diff(f, x):
    h = 1e-50
    return f(x+h) - f(x)

def numerical_diff(f, x):
    h = 1e-4
    return f(x+h/2) - f(x-h/2)

# 偏微分を求める
def numerical_grad(f, x):
    h = 1e-4
    grad = np.zeros_like(x)
    for idx in range(x.size):
        tmp_val_x = x.flat[idx]

        x.flat[idx] = tmp_val_x + h
        fxh1 = f(x)

        x.flat[idx] = tmp_val_x - h
        fxh2 = f(x)

        grad.flat[idx] = (fxh1 - fxh2) / (2*h)
        x.flat[idx] = tmp_val_x

    return grad

def gradient_descent(f, init_x, step_num, lr):
    x = init_x
    for _ in range(step_num):
        grad = numerical_grad(f, x)
        x = x - lr * grad
    return x

def min_squared_error(x):
    return np.sum((np.mean(x) - x) ** 2)

def euclidean_dist(x):
    return np.sum(x ** 2)

if __name__ == '__main__':
    x = np.random.uniform(0, 100, size=(2, 5))
    grad = gradient_descent(euclidean_dist, x, 100, 1e-2)
    print(grad)