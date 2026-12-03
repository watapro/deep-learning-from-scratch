import sys,os
import warnings

# TensorFlowのログを非表示
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
# oneDNNのメッセージをオフにする
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
warnings.filterwarnings('ignore')

import numpy as np
import matplotlib.pyplot as plt
from mnist import load_mnist
import pickle as pk
import torch

#mnistからデータを取得する。
def get_data():
    (x_train,t_train),(x_test,t_test) = load_mnist(flatten=True, normalize=True)
    return x_train,t_train

#あらかじめ用意したパラメータで初期化
def init_network():
    #今動いているこのpythonファイルの絶対パスを取得
    current_dir = os.path.dirname(os.path.abspath(__file__))

    #pythonファイルの絶対パスとファイル名を合体
    file_path = os.path.join(current_dir, "sample_weight.pkl")
    with open(file_path, 'rb') as f:
        network = pk.load(f)

        return network

#mnist手書き文字の予測
def predict(network, x):
    #重みとバイアスの決定
    W1,W2,W3 = network['W1'],network['W2'],network['W3']
    b1,b2,b3 = network['b1'],network['b2'],network['b3']

    #3層ニューラルネットワーク
    #1,2層目ではシグモイド関数で正規化
    #3層目ではソフトマックス関数で確率として出力
    a1 = np.dot(x,W1) + b1
    z1 = torch.sigmoid(torch.from_numpy(a1).float())
    a2 = np.dot(z1.numpy(),W2) + b2
    z2 = torch.sigmoid(torch.from_numpy(a2).float())
    a3= np.dot(z2.numpy(),W3) + b3
    y = torch.softmax(torch.from_numpy(a3).float() ,dim=-1)
    return y.numpy()

x,t = get_data()
network = init_network()

#バッチの数
batch_size = 128

accuracy_cnt = 0
#正しく認識できたか評価
#バッチサイズの数のデータだけ抜き取って学習
for i in range(0, len(x), batch_size):
    x_batch = x[i: i+batch_size]
    y_batch = predict(network,x_batch)
    p = np.argmax(y_batch, axis=1)
    accuracy_cnt += np.sum(p == t[i:i+batch_size])

print(f"accuracy: {accuracy_cnt / len(x)}")

