import numpy as np
import matplotlib.pyplot as plt

def sigmoid(x):
    return 1.0 / (1 + np.exp(-x))

def ReLU(x):
    return np.maximum(0, x)

def tanh(x):
    return np.tanh(x)

input_data = np.random.randn(1000, 100)  # 1000个数据
node_num = 100  # 各个隐藏层的节点数
hidden_layer_size = 5   # 隐藏层层数
activations = {}    # 激活值，字典变量
x = input_data

for i in range(hidden_layer_size):
    if i != 0:
        x = activations[i-1]
    
    # w = np.random.randn(node_num, node_num) * 1
    # w = np.random.randn(node_num, node_num) * 0.01
    w = np.random.randn(node_num, node_num) / np.sqrt(node_num)

    z = np.dot(x, w)
    a = sigmoid(z)
    activations[i] = a

for i, a in activations.items():
    plt.subplot(1, len(activations), i+1)   # 切分画布 subplot(行数，列数，当前是第几个)
    plt.title(str(i+1) + "-layer")
    if i != 0: plt.yticks([], [])   # 除了i=0的位置，别的地方y的刻度统统抹去
    plt.hist(a.flatten(), 30, range=(0, 1))  # 展平a，分成30个区间，（横坐标0,1）之间，绘制直方图，统计的是数字在各个区间分布的个数

plt.show()