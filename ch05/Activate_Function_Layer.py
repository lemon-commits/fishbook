import numpy as np

class Relu:
    def __init__(self):
        self.mask = None  # mask变量是由True和False构成的Numpy数组，把输入小于0的部分保存为True，其他的保存为False
    def forward(self, x):
        self.mask = (x <= 0)   # 生成一个布尔数组，小于等于0的位置为True，其他地方为False
        out = x.copy()  # 需要拷贝，不然改out，输入数据x也会发生变化，numpy特性
        out[self.mask] = 0   # True的位置会变成0，False的位置不变
        return out
    def backward(self, dout):
        dout[self.mask] = 0 # dout用完就丢了，不用copy申请新内存，反向传播中使用正向传播时保存的mask，小于0的直接输出0
        dx = dout
        return dx
    
# sigmoid函数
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
    