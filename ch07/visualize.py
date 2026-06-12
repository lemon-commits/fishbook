import sys, os
sys.path.append(r"D:\Book\202603-202606\fishbook")
import numpy as np
import matplotlib.pyplot as plt
from ch07.simple_convnet import SimpleConvNet

def filter_show(filters, nx=8, margin=3, scale=10): # nx规定每行最多画八个滤波器， margin是滤波器之间的间距，scale是放大倍数
    FN, C, FH, FW = filters.shape
    ny = int(np.ceil(FN / nx))

    fig = plt.figure()
    fig.subplots_adjust(left=0, right=1,bottom=0, top=1, hspace=0.05, wspace=0.05)

    for i in range(FN):
        ax = fig.add_subplot(ny, nx, i+1, xticks=[], yticks=[])
        ax.imshow(filters[i, 0], cmap=plt.cm.gray_r, interpolation='nearest')   # gray_r表示反转灰度图，interpolation='nearest'表示最近邻插值法，这样可以保持滤波器的边缘清晰.i表示抽出第i个滤波器，0表示抽出第一个通道的滤波器，因为我们这里的输入数据是单通道的，所以只有一个通道的滤波器

    plt.show()

network = SimpleConvNet()
filter_show(network.params['W1'])

network.load_params("params.pkl")
filter_show(network.params['W1'])