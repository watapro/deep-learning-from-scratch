import numpy as np

#パラメータの初期化
def init_network():
    #連想配列
    network = {}
    #一層目
    network["W1"] = np.array([[2.0,3.0,4.0], [1.0,-1.0,2.0], [-3.0, -2.0, 3.0]])
    network["B1"] = np.array([2.0,1.5,1.2])
    #二層目
    network["W2"] = np.array([[2.2,2.5],[1.2,2.4],[-1.2,-0.3]])
    network["B2"] = np.array([-2.1,-2.1])
    #三層目
    network["W3"] = np.array([[-1.1,1.5],[-0.5,0.8]])
    network["B3"] = np.array([0.1,0.2])

    return network

#順方向に計算
def forward(network,x):
    W1,W2,W3 = network["W1"],network["W2"],network["W3"]
    B1,B2,B3 = network["B1"],network["B2"],network["B3"]

    a1 = np.dot(x,W1) + B1
    a2 = np.dot(a1,W2) + B2
    y = np.dot(a2,W3) + B3
    return y


#三層ネットワークのインスタンス
network = init_network()
#入力
x = np.array([2.4,-1.2,3.5])

print(forward(network,x))
