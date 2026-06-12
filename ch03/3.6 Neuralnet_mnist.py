# 神经网络处理手写数字识别
# 输入层：28*28=784个神经元
# 隐藏层：设置第一个隐藏层有50个神经元，第二个隐藏层有100个神经元
# 输出层：10个神经元（对应0-9的数字）
import sys, os
sys.path.append(os.pardir) # 当前脚本所在目录的父目录也会被纳入到搜索范围
from dataset.mnist import load_mnist
import pickle
import numpy as np
def get_data():
    (x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True, flatten=True)
    return x_test,t_test # 获取测试数据和标签，normalize=True表示将像素值归一化到0-1之间，one_hot_label=True表示将标签转换为one-hot编码，flatten=True表示将28*28的图像展平为784维的向量
# init_network()函数的作用是读取预先训练好的神经网络的权重和偏置参数，并将它们存储在一个字典中返回。这个字典包含了神经网络的结构和参数，可以用于后续的预测过程。
def init_network():
    with open("dataset/sample_weight.pkl", 'rb') as f:  # 二进制读取模式打开文件
        network = pickle.load(f)  # 从文件对象中读取的序列化字节流，并且将其还原为初始的python对象
        return network

def sigmoid(x):
    return 1 / (1 + np.exp(-x))  # 这里可以直接用在np数组里面，会对数组中的每个元素进行计算，返回一个新的数组，其中每个元素都是sigmoid函数的输出值。

def softmax(a):
    return np.exp(a) / np.sum(np.exp(a)) # 计算softmax函数
# predict()函数的作用是使用神经网络进行预测。它接受一个网络字典和输入数据x，计算每一层的加权输入和输出，并最终返回输出层的结果y。
# 这里面的y对应的数组是一个10维的数组，表示每个数字（0-9）的预测概率。通过np.argmax(y)可以找到预测概率最大的那个数字的索引，从而得到最终的预测结果。
def predict(network, x):
    W1, W2, W3 = network['W1'], network['W2'], network['W3']  # 从网络字典中提取权重矩阵
    b1, b2, b3 = network['b1'], network['b2'], network['b3']  # 从网络字典中提取偏置向量
    a1 = np.dot(x, W1) + b1 # 计算第一层的加权输入,这里代表矩阵乘法，或者是点积运算
    z1 = sigmoid(a1) # 计算第一层的输出 
    a2 = np.dot(z1, W2) + b2 # 计算第二层的加权输入
    z2 = sigmoid(a2) # 计算第二层的输出
    a3 = np.dot(z2, W3) + b3 # 计算输出层的加权输出
    y = softmax(a3)
    return y  #最后返回的是一个（10,)的数组，表示每个数字的预测概率，通过np.argmax(y)可以找到预测概率最大的那个数字的索引，从而得到最终的预测结果。

# 评价识别精度
x, t = get_data() # 获取测试数据和标签，这里面的x是60000*784的二维数组，测试标签t是一个（60000，）的一维数组
network = init_network() # 初始化网络
accuracy_cnt = 0
for i in range(len(x)):
    y = predict(network, x[i])
    p = np.argmax(y) # 返回数组最大值的索引 
    if  p == np.argmax(t[i]):
        accuracy_cnt += 1

# str为的是字符串的拼接，转float是为了得到一个小数，python中两个整数计算之后还是整数
print("Accuracy:" + str(float(accuracy_cnt) / len(x))) # 计算并打印识别精度