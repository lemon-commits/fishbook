# Affine层实则是矩阵的计算图的描述
import sys, os
sys.path.append(r"D:\Book\202603-202606\fishbook")
import numpy as np
from common.gradient import numerical_gradient
from ch05.ch05_layers import *
from collections import OrderedDict
from dataset.mnist import load_mnist

class TwoLayerNet:  # 用正确的顺序连接各层，或者逆序调用各层
    def __init__(self, input_size, hidden_size, output_size, weight_init_std=0.01):
        self.params = {}
        self.params['W1'] = weight_init_std * np.random.randn(input_size, hidden_size)
        self.params['b1'] = np.zeros(hidden_size)
        self.params['W2'] = weight_init_std * np.random.randn(hidden_size, output_size)
        self.params['b2'] = np.zeros(output_size)

        self.layers = OrderedDict()     # 创建有序插入，顺序存储的有序字典
        self.layers['Affine1'] = Affine(self.params['W1'], self.params['b1'])
        self.layers['Relu1'] = Relu()
        self.layers['Affine2'] = Affine(self.params['W2'], self.params['b2'])
        self.lastlayer = SoftmaxWithLoss()

    def predict(self, x):
        for layer in self.layers.values():  # 字典的内置方法，取出value，忽略Key，这里取出的是对象
            x = layer.forward(x)   # 前面在类的定义里面同一用过forward函数了

        return x
    
    def loss(self, x, t):   # 计算损失函数的值
        y = self.predict(x)
        return self.lastlayer.forward(y, t)
    
    def accuracy(self, x, t):  # 计算识别精度
        y = self.predict(x)
        y = np.argmax(y,axis=1)
        if t.ndim !=1:
            t = np.argmax(t, axis=1)
        accuracy = np.sum(y == t) / float(x.shape[0])
        return accuracy
    
    def numerical_gradient(self, x, t):   # 通过数值微分计算关于权重参数的梯度
        loss_W = lambda W: self.loss(x, t)
        grads = {}

        grads['W1'] = numerical_gradient(loss_W, self.params['W1'])  # 这里python不会搞混，如果是类内部的调用，会使用self，否则调用外部模块导入的函数
        grads['b1'] = numerical_gradient(loss_W, self.params['b1'])
        grads['W2'] = numerical_gradient(loss_W, self.params['W2'])
        grads['b2'] = numerical_gradient(loss_W, self.params['b2'])

        return grads
    
    def gradient(self, x, t):   # 通过误差的反向传播，计算关于权重参数的梯度
        grads = {}
    # 这里使用反向传播，必须要触发Affine层的backward链条，否则传播会断掉
        # forward
        self.loss(x, t)
        # backward
        dout = 1
        dout = self.lastlayer.backward(dout)
        layers = list(self.layers.values()) # 取出字典的value，此时layers为[Affine1,Relu,Affine2]
        layers.reverse()  # 倒序排列，反向传播的特点 此时反转为[Affine2,Relu,Affine2]

        for layer in layers:
            dout = layer.backward(dout)  # 不断进行反向传播

        grads['W1'] = self.layers['Affine1'].dW
        grads['b1'] = self.layers['Affine1'].db
        grads['W2'] = self.layers['Affine2'].dW
        grads['b2'] = self.layers['Affine2'].db

        return grads
    
if __name__ == '__main__':
    # 因为反向传播机制的推导比较复杂，所以我们需要引入梯度确认操作
    (x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)
    network = TwoLayerNet(input_size=784, hidden_size=50, output_size=10)

    x_batch = x_train[:3]    # [start:stop:step] 这里是默认从0开始取，取到3（不包括3）
    t_batch = t_train[:3]
    grad_numerical = network.numerical_gradient(x_batch, t_batch)
    grad_backprop = network.gradient(x_batch, t_batch)

    for key in grad_numerical.keys():   # 这里是取字典里面的key,求两种方法所求绝对误差的平均值
        diff = np.average(np.abs(grad_backprop[key] - grad_numerical[key]))  # 这里求的是两种方法所求梯度的误差
        print(key + ":" + str(diff))