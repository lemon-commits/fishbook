# 过拟合：对训练数据效果好，测试数据效果不好
# 主要原因:1.模型参数量多；2.训练数据太少
import sys, os
sys.path.append(r"D:\Book\202603-202606\fishbook")
from dataset.mnist import load_mnist
from ch06.Netlayer import MultiLayerNet
from ch06.optimizer import*
from common.functions import*
import matplotlib.pyplot as plt
(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True)

x_train = x_train[:300]
t_train = t_train[:300]

weight_decay_lambda = 0.1

network = MultiLayerNet(input_size=784, hidden_size_list=[100, 100, 100, 100], output_size=10, weight_decay_lambda=weight_decay_lambda)
optimizer = SGD(lr=0.01)

max_epochs = 201
train_size = x_train.shape[0]
batch_size = 100

train_loss_list = []
train_acc_list = []
test_acc_list = []

iter_per_epoch = max(train_size / batch_size, 1)
epoch_cnt = 0

for i in range(1000000):
    batch_mask = np.random.choice(train_size, batch_size)
    x_batch = x_train[batch_mask]
    t_batch = t_train[batch_mask]

    grads = network.gradient(x_batch, t_batch)
    optimizer.update(network.params, grads)

    if i % iter_per_epoch == 0:
        train_acc = network.accuracy(x_train, t_train)
        test_acc = network.accuracy(x_test, t_test)
        train_acc_list.append(train_acc)
        test_acc_list.append(test_acc)

        epoch_cnt += 1

    if epoch_cnt >= max_epochs:
        break
# draw picture
markers = {'train': 'o', 'test': 's'}
x = np.arange(max_epochs)

plt.plot(x, train_acc_list, marker = 'o', label='train', markevery = 10)
plt.plot(x, test_acc_list, marker = 's', label='test', markevery = 10)
plt.xlabel("epochs")
plt.ylabel("accuracy")
plt.ylim(0, 1.0)
plt.legend(loc='lower right')
plt.show()
