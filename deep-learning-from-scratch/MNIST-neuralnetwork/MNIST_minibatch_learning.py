import numpy as np
from mnist import load_mnist
from two_layer_net import TwoLayerNet

(x_train,t_train),(x_test,t_test) = load_mnist(flatten=True,normalize=True)

train_loss_list = []
#ハイパーパラメータたち
train_size = x_train.shape[0]
batch_size = 128
lr = 1e-2
iters_num = 10000

network = TwoLayerNet(input_size = 784, hidden_size=50, output_size=10, weight_first_std=0.01)



for i in range(iters_num):
    #ミニバッチの取得
    batch_mask = np.random.choice(train_size, batch_size)
    x_batch = x_train[batch_mask]
    t_batch = t_train[batch_mask]

    #勾配の計算
    grad = network.numerical_gradient(x_batch,t_batch)
    #パラメータの更新
    for key in ('W1',"b1","W2","b2"):
      network.params[key] -= lr * grad[key]  

    #学習経過の記録
    loss = network.loss(x_batch,t_batch)
    train_loss_list.append(loss)

