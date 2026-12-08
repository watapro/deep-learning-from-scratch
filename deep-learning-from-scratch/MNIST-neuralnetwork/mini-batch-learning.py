import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
print("NumPy読み込み完了")
from mnist import load_mnist
print("MNIST読み込み完了")
from two_layer_net import TwoLayerNet
print("two_layer_net読み込み完了")

import matplotlib.pyplot as plt

(x_train, t_train), (x_test, t_test) = load_mnist(flatten=True, normalize=True, one_hot_label=True)

train_loss_list = []
train_acc_list = []
test_acc_list = []

# ハイパーパラメータ
train_size = x_train.shape[0]
batch_size = 128
lr = 1e-2
#1エポックあたりの学習回数
iter_per_epoch = max(train_size / batch_size, 1)

# 数値微分は1回に数秒かかるため、動作確認時は10〜100回程度にするのがおすすめです
iters_num = 10

network = TwoLayerNet(input_size=784, hidden_size=50, output_size=10, weight_first_std=0.01)

for i in range(iters_num):
    print(f"{i+1}/{iters_num}回目の学習を開始します")
    # ミニバッチの取得
    batch_mask = np.random.choice(train_size, batch_size)
    x_batch = x_train[batch_mask]
    t_batch = t_train[batch_mask]

    # 勾配の計算
    grad = network.numerical_gradient(x_batch, t_batch)
    # パラメータの更新
    for key in ('W1', 'b1', 'W2', 'b2'):
        network.params[key] -= lr * grad[key]

    # 学習経過の記録
    loss = network.loss(x_batch, t_batch)
    train_loss_list.append(loss)
    print(f"iter {i+1}/{iters_num} - loss: {loss:.4f}")

    #1エポックごとに認識精度を計算
    if (i + 1) % iter_per_epoch == 0:
       train_acc = network.accuracy(x_train, t_train)
       test_acc = network.accuracy(x_test, t_test)
       train_acc_list.append(train_acc)
       test_acc_list.append(test_acc)
       print("train acc, test acc | " + str(train_acc) + str(test_acc))

# 学習結果の可視化
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(train_loss_list)
plt.title("Training Loss")
plt.xlabel("Iteration")
plt.ylabel("Loss")

plt.subplot(1, 2, 2)
plt.plot(train_acc_list, label="Training Accuracy")
plt.plot(test_acc_list, label="Test Accuracy")
plt.title("Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.show()