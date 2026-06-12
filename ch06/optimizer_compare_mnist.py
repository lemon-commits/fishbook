import os, sys
sys.path.append(r"D:\Book\202603-202606\fishbook")
from dataset.mnist import load_mnist
from ch06.optimizer import*
from Netlayer import MultiLayerNet
from utils import smooth_curve
import matplotlib.pyplot as plt

(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)
train_size = x_train.shape[0]
batch_size = 128
max_iteration = 2000

# 实验设定
optimizers = {}
optimizers['SGD'] = SGD()
optimizers['Momentum'] = Momentum()
optimizers['AdaGrad'] = AdaGard()
optimizers['Adam'] = Adam()

networks = {}
train_loss = {}

for key in optimizers.keys():
    networks[key] = MultiLayerNet(input_size=784, hidden_size_list=[100, 100, 100, 100], output_size=10)
    train_loss[key] = []

# 开始训练
for i in range(max_iteration):
    batch_mask = np.random.choice(train_size, batch_size)  # 这里不再沿用之前的epoch设置，因为要记录loss的快速下降
    x_batch = x_train[batch_mask]
    t_batch = t_train[batch_mask]

    for key in optimizers.keys():
        grads = networks[key].gradient(x_batch, t_batch)
        optimizers[key].update(networks[key].params, grads)

        loss = networks[key].loss(x_batch, t_batch)
        train_loss[key].append(loss)

    if i % 100 == 0:
        print("==========" + "iteration:" + str(i) + "==========")
        for key in optimizers.keys():
            loss = networks[key].loss(x_batch, t_batch)
            print(key + ":" +str(loss))

markers = {"SGD": "o", "Momentum": "x", "AdaGrad": "s", "Adam": "D"}
x = np.arange(max_iteration)
for key in optimizers.keys():
    plt.plot(x, smooth_curve(train_loss[key]), marker = markers[key], markevery=100, label=key)   # markevery表示每隔10个点画一个

plt.xlabel("Iterations")
plt.ylabel("loss")
plt.ylim(0, 1)
plt.legend()
plt.show()
