import numpy as np
from common.functions import *
class BatchNormalization:
    def __init__(self, gamma, beta, momentum=0.9, running_mean=None, running_var=None):
        self.gamma = gamma  # 缩放系数
        self.beta = beta    # BatchNormal层的专属参数，平移系数
        self.momentum = momentum
        self.input_shape = None

        self.running_mean = running_mean    # 全局均值
        self.running_var = running_var  # 全局方差

        self.batch_size = None
        self.xc = None
        self.std = None
        self.dgamma = None
        self.dbeta = None
    def forward(self, x, train_flg=True):
        self.input_shape=x.shape
        if x.ndim != 2:
            N, C, H, W = x.shape    # 针对二维和四维情况
            x = x.reshape(N, -1)
        out = self.__forward(x, train_flg)
        return out.reshape(*self.input_shape)
        
    def __forward(self, x, train_flg=True):
        if self.running_mean is None:
            N, D = x.shape  # N表示batch_size, D表示特征维度，即隐藏层的神经元数量
            self.running_mean = np.zeros(D)
            self.running_var = np.zeros(D)
        
        if train_flg:   # 训练阶段
            mu = x.mean(axis=0) # 
            xc = x - mu
            var = np.mean(xc**2, axis=0)    # 注意方差公式，不要写错了！
            std = np.sqrt(var + 10e-7)  # 高斯分布标准化的过程，防止分母为0
            xn = xc / std

            self.batch_size = x.shape[0]
            self.xc = xc
            self.xn =xn
            self.std = std
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mu
            self.running_var = self.momentum * self.running_var + (1-self.momentum) * var
        else:
            xc = x - self.running_mean
            xn = xc / (np.sqrt(self.running_var + 10e-7))

        out = self.gamma * xn + self.beta  # BatchNorm层会对正规化之后的数据进行缩放和平移的变换

        return out
    def backward(self, dout):
        if dout.ndim != 2:
            N, C, H, W = dout.shape
            dout = dout.reshape(N, -1)
        
        dx = self.__backward(dout)

        dx = dx.reshape(*self.input_shape)

        return dx
    
    def __backward(self, dout):
        dbeta = dout.sum(axis=0)
        dgamma = np.sum(self.xn * dout, axis=0)
        dxn = self.gamma * dout
        dxc = dxn / self.std
        dstd = -np.sum((dxn * self.xc) / (self.std * self.std), axis=0)
        dvar = 0.5 * dstd /self.std
        dxc += (2.0 / self.batch_size) * self.xc * dvar
        dmu = np.sum(dxc, axis=0)
        dx = dxc - dmu / self.batch_size

        self.dgamma = dgamma
        self.dbeta = dbeta

        return dx
    

class Dropout:
    def __init__(self, dropout_ration=0.5):
        self.dropout_ration = dropout_ration
        self.mask =None

    def forward(self, x, train_flg=True):
        if train_flg:
            self.mask = np.random.rand(*x.shape) > self.dropout_ration  # 正向传播时，self.mask生成和x同形状的数组，以false的形式表达要删除的神经元，将值比ration大的设置成True
            return x * self.mask    # 乘的时候，python将True设置为1，false设置为0（训练的时候可以删除神经元）
        else:
            return x * (1.0 - self.dropout_ration)  # 测试的时候不允许删除神经元
        
    def backward(self, dout):
        return dout * self.mask # dout是上游传回的梯度，这里传回的是过滤之后的梯度
    

    