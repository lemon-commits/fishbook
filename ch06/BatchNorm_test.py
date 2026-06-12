import numpy as np
import sys, os 
sys.path.append(r"D:\Book\202603-202606\fishbook")
import matplotlib.pyplot as plt
from dataset.mnist import load_mnist
from ch06.optimizer import SGD, Adam
from ch06.Netlayer_extend import MultiLayernetExtend

(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True)

x_train = x_train[:1000]    # 只保留前面的1000行
t_train = t_train[:1000]

max_epochs = 20
train_size = x_train.shape[0]
batch_size = 100
learning_rate = 0.01

def __train(weight_init_std):   # 这个train函数仅限于在本文件中使用（君子协定），import*不会被调用进去，但是指明文件的调用是可以的
    bn_network = MultiLayernetExtend(input_size=784, hidden_size_list=[100, 100, 100, 100],output_size=10,
                                     weight_init_std=weight_init_std, use_batchroom=True)
    network = MultiLayernetExtend(input_size=784, hidden_size_list=[100, 100, 100, 100],output_size=10,
                                     weight_init_std=weight_init_std)
    
    optimizer = SGD(lr=learning_rate)

    train_acc_list = []
    bn_train_acc_list = []

    iter_per_epoch = max(train_size / batch_size, 1)
    epoch_cnt = 0

    for i in range(10000000000):
        batch_mask = np.random.choice(train_size, batch_size)
        x_batch = x_train[batch_mask]
        t_batch = t_train[batch_mask]
        
        for _network in (bn_network, network):  # turple
            grads = _network.gradient(x_batch, t_batch)
            optimizer.update(_network.params, grads)

        if i % iter_per_epoch == 0:
            train_acc = network.accuracy(x_train, t_train)
            bn_train_acc = bn_network.accuracy(x_train, t_train)

            train_acc_list.append(train_acc)
            bn_train_acc_list.append(bn_train_acc)
            print("epoch:" + str(epoch_cnt) + " | " + str(train_acc) + " - " + str(bn_train_acc))

            epoch_cnt += 1

            if epoch_cnt >= max_epochs:
                break

    return train_acc_list, bn_train_acc_list

# 设置作图程序
weight_scale_list = np.logspace(0, -4, num=16)  # 生成一组对数分布的等差数列(不是自然数意义的等差数列) (start，stop，num)包括start但是不包括end
x = np.arange(max_epochs)   # 这里作为横坐标的值

for i, w in enumerate(weight_scale_list):   # 遍历列表的时候，同时拿到列表的索引和值
    print( "============== " + str(i+1) + "/16" + " ==============")
    train_acc_list, bn_train_acc_list = __train(w)

    plt.subplot(4, 4, i+1)  # 4行4列，每次激活第i+1个小格子画图
    plt.title("W:" + str(w))

    if i == 15: # 画最后一张图的时候，才激活label，如果不这样分开处理的话，plt.legend()会弹出 16 个一模一样的图例框
        plt.plot(x, bn_train_acc_list, label='Batch Normalization', markevery=2)    # markevery表示每隔两个epoch才画一个点
        plt.plot(x, train_acc_list, linestyle = "--", label='Normal(without BatchNorm)', markevery=2)
    else:
        plt.plot(x, bn_train_acc_list, markevery=2)
        plt.plot(x, train_acc_list, linestyle="--", markevery=2)

    plt.ylim(0, 1.0)
    if i % 4: # 不为0才为真，为0则为假
        plt.yticks([])  # 把y轴的刻度抹去
    else:
        plt.ylabel("accuracy")
    if i < 12:
        plt.xticks([])
    else:
        plt.xlabel("epochs")
    plt.legend(loc='lower right')
    
plt.show()


