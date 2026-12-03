import os, sys
sys.path.append(os.pardir)

import numpy as np
from mnist import load_mnist

from common.functions import *
from gradient_descent import numerical_grad

class TwoLayerNet:

    #バラメータの初期値を設定
    def __init__(self,input_size,hidden_size,output_size,weight_first_std):

        self.params = {}
        self.params['W1'] = weight_first_std * np.random.randn(input_size,hidden_size)
        self.params['b1'] = np.zeros(hidden_size)
        self.params['W2'] = weight_first_std * np.random.randn(hidden_size,output_size)
        self.params['b2'] = np.zeros(output_size)
    
    #ソフトマックス関数により各数字についてその数字である確率を計算
    def predict(self,x):
        W1 = self.params['W1']
        b1 = self.params['b1']
        W2 = self.params['W2']
        b2 = self.params['b2']


        a1 = np.dot(x, W1) + b1
        z1 = sigmoid(a1)
        a2 = np.dot(z1, W2) + b2
        y = softmax(a2)

        return y 
    
    #x:入力データ,t:教師データ
    def loss(self,x,t):
        y = self.predict(x)
        
        return cross_entropy_error(y,t)
    
    
    #正答率を求める
    def accuracy(self,x,t):
        y = self.predict(x)
        y = np.argmax(y,axis=1)
        t = np.argmax(t, axis=1)

        accuracy = np.sum(y == t) / float(x.shape[0])
        return accuracy
    
    #勾配を求める
    def numerical_gradient(self,x,t):
        loss_W = lambda W: self.loss(x,t)

        grads = {}
        for key in self.params:
            grads[key] = numerical_grad(loss_W,self.params[key])

        return grads