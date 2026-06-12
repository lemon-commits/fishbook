import numpy as np
import sys, os
sys.path.append(r"D:\Book\202603-202606\fishbook")
from ch05.ch05_layers import *
from common.gradient import numerical_gradient
from collections import OrderedDict
class MultiLayerNet:    # 这里比ch05的TwoLayerNet更全面，不再是两层。
    def __init__(self, input_size, hidden_size_list, output_size, 
                 activation='relu', weight_init_std='relu', weight_decay_lambda=0):
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size_list = hidden_size_list
        self.hidden_layer_num = len(hidden_size_list)
        self.weight_decay_lambda = weight_decay_lambda
        self.params = {}

        self.__init_weight(weight_init_std)  # 这种写法表示是本类内部的一个私有方法，取专门完成初始化权重这个工作

        activation_layer = {'sigmoid': Sigmoid, 'relu': Relu}
        self.layers = OrderedDict()

        for idx in range(1, self.hidden_layer_num+1):
            self.layers['Affine' + str(idx)] = Affine(self.params['W' + str(idx)], self.params['b' + str(idx)])
            self.layers['Activation_function' + str(idx)] = activation_layer[activation]()  # 加括号相当于创造一个Relu类，进行实例化

        idx = self.hidden_layer_num + 1
        self.layers['Affine' + str(idx)] = Affine(self.params['W' + str(idx)], self.params['b' + str(idx)])

        self.last_layer = SoftmaxWithLoss()

    def __init_weight(self, weight_init_std):
        all_size_list = [self.input_size] + self.hidden_size_list + [self.output_size]  # 记录每一层的神经元个数
        for idx in range(1, len(all_size_list)):
            scale = weight_init_std
            if str(weight_init_std).lower() in ('relu', 'he'):  # 防御性编程，lower表示全部转换成小写，relu的别名是he
                scale = np.sqrt(2.0 / all_size_list[idx - 1])  # 这个是缩放比例，也叫尺度
            elif str(weight_init_std).lower() in ('sigmoid', 'xavier'):
                scale = np.sqrt(1.0 / all_size_list[idx - 1])  # sigmoid函数的缩放尺度为根号（1.0 / 前一层的神经元个数）

            self.params['W' + str(idx)] = scale * np.random.randn(all_size_list[idx-1], all_size_list[idx])  # 生成一个二维的随机数字矩阵，数值符合(0,1)正态分布,这里传递的数字
            self.params['b' + str(idx)] = np.zeros(all_size_list[idx])  # 这里是数字，用zeros，zeros_like传入的是数组和元组对象
    def predict(self, x):
        for layer in self.layers.values():
            x = layer.forward(x)   # 相当于Affine层的前向传播

        return x
    
    def loss(self, x, t):
        y = self.predict(x)
        weight_decay = 0
        for idx in range(1, self.hidden_layer_num + 2):
            W = self.params['W' + str(idx)]
            weight_decay += 0.5 * self.weight_decay_lambda * np.sum(W**2)   # weight_decay表示权重衰减，用来防止算法过拟合

        return self.last_layer.forward(y, t) + weight_decay
    
    def accuracy(self, x, t):
        y = self.predict(x)
        y = np.argmax(y, axis=1)
        if t.ndim != 1:
            t = np.argmax(t, axis=1)
        
        accuracy = np.sum(y==t) / float(x.shape[0])
        return accuracy
    
    def numerical_gradient(self, x, t):
        loss_W = lambda: self.loss(x, t)

        grads = {}
        for idx in range(1, self.hidden_layer_num+2):
            grads['W' + str(idx)] = numerical_gradient(loss_W, self.params['W' + str(idx)])
            grads['b' + str(idx)] = numerical_gradient(loss_W, self.params['b' + str(idx)])

        return grads
    
    def gradient(self, x, t):   # 反向传播求梯度
        # forward
        self.loss(x, t)
        # backward
        dout = 1 
        dout = self.last_layer.backward(dout)
        
        layers = list(self.layers.values())
        layers.reverse()

        for layer in layers:
            dout = layer.backward(dout)

        grads = {}

        for idx in range(1, self.hidden_layer_num+2):
            grads['W' + str(idx)] = self.layers['Affine' + str(idx)].dW + self.weight_decay_lambda * self.layers['Affine' + str(idx)].W     # 这里需要加一个惩罚项
            grads['b' + str(idx)] = self.layers['Affine' + str(idx)].db

        return grads
    