import sys, os
sys.path.append(r"D:\Book\202603-202606\fishbook")
import matplotlib.pyplot as plt
from dataset.mnist import load_mnist
import numpy as np
from ch06.Netlayer import MultiLayerNet
from ch06.trainer import Trainer
from ch06.utils import shuffle_dataset

(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True)

x_train = x_train[:500]
t_train = t_train[:500]

validation_rate = 0.2
validation_num = int(x_train.shape[0] * validation_rate)

x_train, t_train = shuffle_dataset(x_train, t_train)

x_val = x_train[:validation_num]
t_val = t_train[:validation_num]

x_train = x_train[validation_num:]
t_train = t_train[validation_num:]

def __train(lr, weight_decay, epocs=50):
    network = MultiLayerNet(input_size=784, hidden_size_list=[100, 100, 100, 100, 100], output_size=10,
                            weight_decay_lambda=weight_decay)
    trainer = Trainer(network, x_train, t_train, x_val, t_val,
                      epochs=epocs, mini_batch_size=100,
                      optimizer='sgd', optimizer_param={'lr': lr}, verbose=False)
    trainer.train()

    return trainer.test_acc_list, trainer.train_acc_list

optimization_trial = 100
results_val = {}
results_train = {}
for _ in range(optimization_trial):   # 在循环变量里面用不到计数器，那么可以使用下划线来代替
    weight_decay = 10 ** np.random.uniform(-8, -4)  # 返回-8到-4之间的一个随机数
    lr = 10 ** np.random.uniform(-6, -2)

    val_acc_list, train_acc_list = __train(lr, weight_decay)
    print("val acc:" + str(val_acc_list[-1]) + " | lr:" + str(lr) + " | weight decay:" + str(weight_decay))  # 这里的val_acc_list[-1]取的是列表中的最后一个元素
    key = "lr:" + str(lr) + "weight decay" + str(weight_decay)
    results_val[key] = val_acc_list
    results_train[key] = train_acc_list

print("=========== Hyper-Parameter Optimization Result ===========")
graph_draw_num = 20
col_num = 5
row_num = int(np.ceil(graph_draw_num / col_num))    # 计算理想行数，ceil函数是向上取整函数，返回大于或等于x的最小整数
i = 0
for key, val_acc_list in sorted(results_val.items(), key=lambda x: x[1][-1], reverse=True):   # x代表items()取出的键值对，x[1]代表val_acc_list,x[1][-1]表示val_acc_list中的最后一个元素，是按照这个进行降序排列
# results_val.items()表示的其实是一个列表，列表中的元素是一个一个的元组, x[1]表示的是元组中的第二个元素，即为val_acc_list
    print("Best-" + str(i+1) + "(val acc:" + str(val_acc_list[-1]) + ") | " + key)

    plt.subplot(row_num, col_num, i+1)
    plt.title("Best-" + str(i+1))
    plt.ylim(0.0, 1.0)
    if i % 5: plt.yticks([])  # 非0为真，即每行的第二、三、四列不显示y轴刻度，第一列显示y轴刻度
    plt.xticks([])
    x = np.arange(len(val_acc_list))
    plt.plot(x, val_acc_list)
    plt.plot(x, results_train[key], "--")
    i += 1

    if i >= graph_draw_num: # 取前20个
        break

plt.show()