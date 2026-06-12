# mini-batch实现
# 以交叉熵误差为例，计算所有训练数据的损失函数总和
import sys, os
sys.path.append("D:/Book/202603-202606/fishbook")
import numpy as np
from dataset.mnist import load_mnist

(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)
# 从训练数据中随机抽取10个数据，组成一个小批量,使用 np.random.choice()函数实现随机抽取数据的功能。

train_size = x_train.shape[0]  # x_train.shape返回的是一个元组(60000, 784)，表示x_train的维度大小，shape[0]表示第一个维度的大小，即训练数据的数量
print(train_size) # 输出训练数据的数量
batch_size = 10
batch_mask = np.random.choice(train_size, batch_size)
x_batch = x_train[batch_mask]
t_batch = t_train[batch_mask]

delta = 1e-7
# 设计可以同时计算单个数据和批量数据的交差误差熵
def cross_entropy_error_one_hot_True(y, t):
    if y.ndim == 1: 
        t = t.reshape(1, t.size) # t.size返回的是t的元素总数
        y = y.reshape(1, y.size)
    batch_size = y.shape[0]
    return -np.sum(t * np.log(y + delta)) / batch_size
def cross_entropy_error_one_hot_False(y, t):  # 这里的t是一个（60000，）的数组，标签直接使用数字标签 这里不再使用one-hot编码，交差误差熵的计算方式变了！
    if y.ndim == 1:
        t = t.reshape(1, t.size)  # 这里的t就是正确的数字标签
        y = y.reshape(1, y.size)  # y已经被重塑为一维数组
    batch_size = y.shape[0]
    return -np.sum(np.log(y[np.arange(batch_size), t] + delta)) / batch_size  # np.arange(batch_size)表示行索引，这里处理的化简之后的公式

# 设定损失函数：在神经网络中，我们要寻找使损失函数尽可能小的参数，设置准确率为指标，那么很多地方的导数会变成0（因为微调参数，准确率不会变化，或者是突然的，不连续的变化），导致参数无法更新，激活函数也不会使用阶跃函数，因为阶跃函数在非0的位置导数都为0
# 激活函数使用sigmoid函数，他的导数在任何地方导数都不会为0