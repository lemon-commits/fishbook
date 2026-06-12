import sys, os
sys.path.append(os.pardir) #当前脚本所在目录的父目录也会被纳入到搜索范围
import numpy as np
from dataset.mnist import load_mnist
from PIL import Image

def image_show(img):
    pil_img = Image.fromarray(np.uint8(img)) #将输入的图像数据转换为PIL图像对象，np.uint8是将图像数据转换为8位无符号整数类型，这样每个像素的值都在0到255之间。
# 这里面需要输入的是一个二维数组(灰度图像)，或者是三维数组（彩色图像）
    pil_img.show()  # 显示图片

(x_train, t_train), (x_test, t_test) = load_mnist(flatten = True, normalize = False) #展平图像，但是不做归一化处理
img = x_train[0] # 训练数据的第一张图像（类似于二维数组）
label = t_train[0]
print(label)  #标签
print(img.shape)  #图像的形状，展平后是784个像素
img = img.reshape(28, 28) #展平后的图像重塑为原来的尺寸 适配image_show函数
image_show(img) #显示图像