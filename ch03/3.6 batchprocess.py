import numpy as np
import sys, os
sys.path.append("D:/Book/202603-202606/fishbook") # os.pardir存在风险，直接使用绝对路径
from dataset.mnist import load_mnist
import pickle

def get_data():
    (x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=False, flatten=True)  #批处理版本的one_hot_label表示标签不能转换成为one-hot编码。(即后面的标签不是100*10的二维数组)
    return x_test,t_test # 获取测试数据和标签，normalize=True表示将像素值归一化到0-1之间，one_hot_label=True表示将标签转换为one-hot编码，flatten=True表示将28*28的图像展平为784维的向量
def init_network():
    with open("dataset/sample_weight.pkl", 'rb') as f:  # 二进制读取模式打开文件
        network = pickle.load(f)  # 从文件对象中读取的序列化字节流，并且将其还原为初始的python对象
        return network
def sigmoid(x):
    return 1/(1+np.exp(-x))
def softmax(a):
    return np.exp(a) / np.sum(np.exp(a)) # 计算softmax函数
def predict(network, x):
    W1, W2, W3 = network['W1'], network['W2'], network['W3']  # 从网络字典中提取权重矩阵
    b1, b2, b3 = network['b1'], network['b2'], network['b3']  # 从网络字典中提取偏置向量
    a1 = np.dot(x, W1) + b1 # 计算第一层的加权输入,这里代表矩阵乘法，或者是点积运算
    z1 = sigmoid(a1) # 计算第一层的输出 
    a2 = np.dot(z1, W2) + b2 # 计算第二层的加权输入
    z2 = sigmoid(a2) # 计算第二层的输出
    a3 = np.dot(z2, W3) + b3 # 计算输出层的加权输出
    y = softmax(a3)
    return y

x, t = get_data() 
# print(t[0:100])  这里如果设置的是one_hot_label=True，那么最后得到的是二维数组的形式，下面比较的时候会出错
network = init_network()
accuracy_cnt = 0
# 批处理运算的处理
batch_size = 100
for i in range(0, len(x),batch_size): # len(x)返回的是第一个维度的大小
    x_batch = x[i:i+batch_size] # 取出一个批次的输入数据(第i行到第i+batch_size-1行)
    y_batch = predict(network, x_batch) # 批处理运算，这里返回的是一个（100,10）的二维数组，表示每个批次中每个输入数据的预测概率
    p = np.argmax(y_batch, axis=1) #axis即为轴，取0表示按照垂直向下的方向，取1表示按照水平向右的方向
    accuracy_cnt += np.sum(p == t[i:i+batch_size])
print("Accuracy:" + str(float(accuracy_cnt) / len(x)))