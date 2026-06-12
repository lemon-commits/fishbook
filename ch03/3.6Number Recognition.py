import sys, os
sys.path.append(os.pardir)
from dataset.mnist import load_mnist
# (训练图像，训练标签)，(测试图像，测试标签)读入mnist数据集，normalize参数将图像的像素值正规化为0.0~1.0，one_hot_label参数将标签作为one-hot数组返回，flatten参数将图像展开为一维数组。
(x_train, t_train), (x_test, t_test) = load_mnist(flatten = True, normalize = False) #展平图像，但是不做归一化处理
print(x_train.shape)  #(60000, 784)  
print(t_train.shape)  #(60000,)
print(x_test.shape)   #(10000, 784)
print(t_test.shape)   #(10000,)
# shape是一个元组，返回数组的维度。60000是训练数据的数量，784是每个图像的像素数量（28*28）。同样，测试数据有10000个图像，每个图像也是784个像素。
