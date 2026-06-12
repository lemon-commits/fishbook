# 反向传播进行的手写数字识别
import sys, os
sys.path.append(r"D:\Book\202603-202606\fishbook")
import numpy as np
from dataset.mnist import load_mnist
from Affine_SoftMax_Layer import TwoLayerNet
import matplotlib.pyplot as plt

(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)
network = TwoLayerNet(input_size=784, hidden_size=50, output_size=10)

iters_num = 10000
train_size = x_train.shape[0]
batch_size = 100
learning_rate = 0.1
train_loss_list = []
train_acc_list = []
test_acc_list = []

iter_per_epoch = max(train_size / batch_size, 1)  # epoch是一个计数单位，用batch_size跑完一遍的次数，记为一轮epoch

for i in range(iters_num):  # 大程序跑10000次
    batch_mask = np.random.choice(train_size, batch_size)  # 每次循环的从train_size张图片中循环的抽出batch_size张图片
    x_batch = x_train[batch_mask]
    t_batch = t_train[batch_mask]
    # 通过反向传播求梯度
    grad = network.gradient(x_batch, t_batch)
    for key in (network.params.keys()):
        network.params[key] -= learning_rate * grad[key]
    loss = network.loss(x_batch, t_batch)
    train_loss_list.append(loss)   # 训练过程中的损失函数
    
    if i % iter_per_epoch == 0:
        train_acc = network.accuracy(x_train, t_train)
        train_acc_list.append(train_acc)
        test_acc = network.accuracy(x_test, t_test)
        test_acc_list.append(test_acc)

epochs = np.arange(len(train_acc_list))

plt.plot(epochs, train_acc_list, label = 'train acc', color = 'blue', linestyle = '-')
plt.plot(epochs, test_acc_list, label = 'test acc', color = 'red', linestyle = '--')

plt.xlabel('epochs')
plt.ylabel('accuracy')
plt.ylim(0, 1.0)
plt.title("Train and Test Acc")
plt.legend(loc = 'lower right')

plt.show()
