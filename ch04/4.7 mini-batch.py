import numpy as np
import sys, os
sys.path.append(r"D:\Book\202603-202606\fishbook")
from dataset.mnist import load_mnist
from algorithm import TwoLayerNet
import matplotlib.pyplot as plt

(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)

train_loss_list = []  # 记录训练过程
iters_num = 10000
train_size = x_train.shape[0]
batch_size = 100
learning_rate = 0.01
network = TwoLayerNet(input_size=784, hidden_size=50, output_size=10)

for i in range(iters_num):
    batch_mask = np.random.choice(train_size, batch_size)  # 每次循环从60000张图片中随机抽取batch_size张图片
# np.random.choice(a, size=None, replace=True, p=None), a表示的是摸球的范围（可以是一个数组/数字），size表示摸多少个，可以是一个数字，也可以是一个元组，replace表示是否放回，p表示是概率，默认等概率
    x_batch = x_train[batch_mask]
    t_batch = t_train[batch_mask]
# 计算梯度
    grad = network.gradient(x_batch, t_batch) # 对x求关于t的偏导
    
    for key in ('W1', 'b1', 'W2', 'b2'):  # 更新参数
        network.params[key] -= learning_rate * grad[key]

    loss = network.loss(x_batch, t_batch)
    train_loss_list.append(loss)
    if i % 100 == 0:
        print(f"Iteration={i},Loss={loss}")
plt.plot(train_loss_list, label = 'Train_loss')
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.title('Train_Loss')
plt.show()





