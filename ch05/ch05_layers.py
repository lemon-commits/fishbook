import numpy as np
from common.functions import *
class Relu:
    def __init__(self):
        self.mask = None

    def forward(self, x):
        self.mask = (x <= 0)
        out = x.copy()
        out[self.mask] = 0

        return out
    
    def backward(self, dout):
        dout[self.mask] = 0  # 只有原来的值小于等于0，才会被赋值为0
        dx = dout   # 这里可以直接return dout，但是这样写，是为了保持接口的一致性，dx是经过处理的dout，传递给神经网络的上一层
        return dx
    
class Sigmoid:
    def __init__(self):
        self.out = None

    def forward(self, x):
        out = 1 / (1 + np.exp(-x))
        self.out = out
        return out
    
    def backward(self, dout):
        dx = dout * (1.0 - self.out) * self.out
        return dx
    
class Affine:
    def __init__(self, W, b):
        self.W = W
        self.b = b
        self.x = None
        self.original_x_shape = None
        self.dW = None
        self.db = None

    def forward(self, x):
        self.original_x_shape = x.shape
        x = x.reshape(x.shape[0], -1)  # 转成二维的，-1的意思是自动计算值，total / s.shape[0]
        self.x = x

        out = np.dot(self.x, self.W) + self.b
        return out
    

    def backward(self, dout):
        dx = np.dot(dout, self.W.T)
        self.dW = np.dot(self.x.T, dout)  # 这里返回的是权重的梯度
        self.db = np.sum(dout,axis=0)  # 计算的是偏置的梯度

        dx = dx.reshape(*self.original_x_shape)  # *表示解包操作，即把二维矩阵，按照之前的维度还原回去

        return dx

class SoftmaxWithLoss:
    def __init__(self):
        self.loss = None
        self.y = None
        self.t = None

    def forward(self, x, t):
        self.t = t
        self.y = softmax(x)
        self.loss = cross_entropy_error(self.y, self.t)

        return self.loss
    
    def backward(self, dout=1):
        batch_size = self.t.shape[0]
        if self.t.size == self.y.size:   # 对应one - hot编码, t is a martix
            dx = (self.y - self.t) / batch_size
        else:
            dx = self.y.copy()
            dx[np.arange(batch_size), self.t] -= 1
            dx = dx / batch_size

        return dx
    