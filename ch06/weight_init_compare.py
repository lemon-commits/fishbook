import os, sys
sys.path.append(r"D:\Book\202603-202606\fishbook")
import numpy as np
import matplotlib.pyplot as plt
from dataset.mnist import load_mnist
from ch06.utils import smooth_curve
from ch06.Netlayer import MultiLayerNet
from ch06.optimizer import SGD

(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)

train_size = x_train.shape[0]
batch_size = 128
max_iterations = 2000

# 实验设定
weight_init_types = {'std=0.01': 0.01, 'Xavier': 'sigmoid', 'He': 'relu'}
optimizer = SGD(lr=0.01)

networks = {}
train_loss = {}

for key, weight_type in weight_init_types.items():
    networks[key] = MultiLayerNet(input_size=784, hidden_size_list=[100, 100, 100, 100], output_size=10, weight_init_std=weight_type)
    train_loss[key] = []    # 声明train_loss[key]是一个列表的变量，用于记录迭代过程中的train_loss

# 训练的开始
for i in range(max_iterations):
    batch_mask = np.random.choice(train_size, batch_size)
    x_batch = x_train[batch_mask]
    t_batch = t_train[batch_mask]

    for key in weight_init_types.keys():
        grads = networks[key].gradient(x_batch, t_batch)
        optimizer.update(networks[key].params, grads)

        loss = networks[key].loss(x_batch, t_batch)
        train_loss[key].append(loss)

    if i % 100 == 0:
        print("========" + "iteration" + str(i) + "========")

        for key in weight_init_types.keys():
            loss = networks[key].loss(x_batch, t_batch)
            print(key + ":" + str(loss))
# 画图
markers = {'std=0.01': 'o', 'Xavier': 's', 'He': 'D'}
x = np.arange(max_iterations)

for key in weight_init_types.keys():
    plt.plot(x, smooth_curve(train_loss[key]), marker = markers[key], markevery=100, label=key)

plt.xlabel("Iteration")
plt.ylabel("loss")
plt.ylim(0, 2.5)
plt.legend()
plt.show()