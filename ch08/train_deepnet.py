from json import load
import sys, os
sys.path.append(r"D:\Book\202603-202606\fishbook")
import numpy as np
import matplotlib.pyplot as plt
from dataset.mnist import load_mnist
from ch08.deep_convnet import DeepConvNet
from common.trainer import Trainer

(x_train, t_train), (x_test, t_test) = load_mnist(flatten=False)

network = DeepConvNet()
""" trainer = Trainer(network, x_train, t_train, x_test, t_test,
                  epochs=20, mini_batch_size=100,
                  optimizer="Adam", optimizer_param={"lr":0.001},
                  evaluate_sample_num_per_epoch=1000)
trainer.train()
network.save_params("deep_convnet_params.pkl") """

network.load_params("deep_convnet_params.pkl")
test_acc = network.accuracy(x_test, t_test)
print("test acc:", test_acc)