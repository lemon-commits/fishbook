# epoch:他是一个单位，表示学习过程中所有训练数据均被使用过一次时的更新次数，每次经过一个epoch，我们就要记录一下训练数据和测试数据的识别精度
# 比如10000笔数据，mini-batch为100时，100次就是一个epoch
import sys, os
sys.path.append(r"D:\Book\202603-202606\fishbook")
import numpy as np
from dataset.mnist import load_mnist
from algorithm import TwoLayerNet
import matplotlib.pyplot as plt
(x_train, t_train), (x_test, t_test)  = load_mnist(normalize=True, one_hot_label=True)

train_loss_list = []
train_acc_list = []
test_acc_list = []

iters_num = 10000
batch_size = 100
train_size = x_train.shape[0]
learning_rate = 0.01

iter_per_epoch = max(train_size / batch_size, 1)  # 保证最小也能取到1
network = TwoLayerNet(input_size=784, hidden_size=50, output_size=10)

for i in range(iters_num):
    batch_mask = np.random.choice(train_size, batch_size)  # 每次循环从60000张图片中随机抽取batch_size张图片
    x_batch = x_train[batch_mask]
    t_batch = t_train[batch_mask]

    grad = network.gradient(x_batch, t_batch) # 对x求关于t的偏导
    
    for key in ('W1', 'b1', 'W2', 'b2'):  # 更新参数
        network.params[key] -= learning_rate * grad[key]

    loss = network.loss(x_batch, t_batch)
    train_loss_list.append(loss)
    if i % iter_per_epoch == 0:
        train_acc = network.accuracy(x_train, t_train)
        test_acc = network.accuracy(x_test, t_test)
        train_acc_list.append(train_acc)
        test_acc_list.append(test_acc)
epochs = np.arange(len(train_acc_list))
plt.plot(epochs, train_acc_list, label = 'train acc', color = 'blue', linestyle = '-')
plt.plot(epochs, test_acc_list, label = 'test acc', color = 'red', linestyle = '--')

plt.xlabel('epochs')
plt.ylabel('accuracy')
plt.ylim(0, 1.0)
plt.title("Train and Test Acc")
plt.legend(loc='lower right')

plt.show()    