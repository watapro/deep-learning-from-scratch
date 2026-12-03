import numpy as np

#<正規化関数>

#ステップ関数
def step_function(x):
    y = x > 0 #bool値をとる
    return y.astype(np.int16)

#reLU関数
def reLU_function(x):
    return np.maximum(0,x)

#ソフトマックス関数
def softmax(x):
    x_exp = np.exp(x-np.max(x))
    x_exp_sum = np.sum(x_exp)

    y = x_exp / x_exp_sum
    return y

#シグモイド関数
def sigmoid(x):
    return 1 /(1 + np.exp(-x))

def sigmoid_df(x):
    return sigmoid(x)*(1 - sigmoid(x))

#<評価関数>

#クロスエントロピー誤差
def cross_entropy_error(y,t):
    # 値が0のとき負の無限大に発散してしまうので微小量を足しておく
    delta = 1e-7
    return - np.sum(t * np.log(y + delta))

#最小二乗誤差
def min_squared_error(x,W,b,y):
    return np.sum((y - (np.dot(x,W)+b))**2)
