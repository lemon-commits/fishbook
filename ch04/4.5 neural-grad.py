# 损失函数用L表示， 权重用W矩阵表示
# 实现一个simpleNet的类
import numpy as np
import sys, os
sys.path.append("D:\Book\202603-202606\fishbook")

def softmax(x):  # 这里针对的是二维的的数据,和之前的写法不一样
    x = x - np.max(x, axis=-1, keepdims=True)  # keepdims=True保持维度不变，不然他会把（100,10）变成（100,）的数组，axis=-1表示取最后一个维度。这个公式表示，对于每一行的10个数据，减去这一行的最大值。
    return np.exp(x) / np.sum(np.exp(x), axis = -1, keepdims=True) # 这样处理公式不会发生变化，但是数值上不会溢出，因为exp的指数为负数时，数值永远在[0,1]之间。这里的axis为-1，表示对每一行进行求和，这样子写是针对（100,10）的数据。

def cross_entropy_error(y, t):
    if y.ndim == 1:
        t = t.reshape(1, t.size)
        y = y.reshape(1, y.size)
    if t.size == y.size:  # one-hot-vector转数字标签
        t = t.argmax(axis=1)
    batch_size = y.shape[0]
    return -np.sum(np.log(y[np.arange(batch_size),t] + 1e-7)) / batch_size
def numerical_gradient(f, x):  # 具备泛用性的求梯度公式
    h = 1e-4 # 步长
    grad = np.zeros_like(x) # 存储梯度
    it = np.nditer(x, flags=['multi_index'], op_flags=['readwrite'])  # 迭代器，multi_index表示可以使用多维索引，op_flags=['readwrite']表示可以读写
    while not it.finished:  # 这里的it是一个对象！
        idx =  it.multi_index  # 获取当前的索引
        temp_val = x[idx]
        x[idx] = temp_val + h
        fxh1= f(x)
        x[idx] = temp_val - h
        fxh2 = f(x)
        grad[idx] = (fxh1 - fxh2) /(2*h)
        x[idx] = temp_val
        it.iternext()
    return grad

class simpleNet:
    def __init__(self):
        self.W =np.random.rand(2,3) # 权重矩阵,随机初始化
    def predict(self, x):
        return np.dot(x, self.W)
    def loss(self, x, t):
        z = self.predict(x)
        y = softmax(z)
        loss = cross_entropy_error(y, t)
        return loss

#直接写一个匿名函数求梯度
f = lambda w: net.loss(x, t) # 这里的w是一个占位符，表示这个函数的输入参数是w，但是在这个函数中并没有使用w这个变量，而是使用了net.loss(x, t)这个函数来计算损失值。这个函数的作用是计算损失值，并且返回这个损失值。
net = simpleNet()
x = np.array([0.6, 0.9]) # 输入数据
t = np.array([0, 0, 1]) # 正确的标签
print(numerical_gradient(f, net.W))


p = net.predict(x)
print(p)
print(np.argmax(p))
print(net.loss(x, t))
