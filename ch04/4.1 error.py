import numpy as np
# 分类问题中，最小均方误差在预测正确时最小
def mean_squared_error(y,t):
    return 0.5 * np.sum((y-t)**2)  # np数组形式
t = [0, 0, 1, 0, 0, 0, 0, 0, 0, 0] # 正确标签
y = [0.1, 0.05, 0.6, 0.0, 0.05, 0.1, 0.0, 0.1, 0.0, 0.0] # 神经网络的输出
y1 = [0.1, 0.05, 0.1, 0.0, 0.05, 0.1, 0.0, 0.6, 0.0, 0.0] # 神经网络的输出
print(mean_squared_error(np.array(y),np.array(t)))
print(mean_squared_error(np.array(y1),np.array(t)))
# 交叉熵误差
def cross__entropy_error(y, t):
    delta = 1e-7
    return -np.sum(t * np.log(y +delta))  # 防止y中出现0，加上一个修正值
print(cross__entropy_error(np.array(y),np.array(t)))
print(cross__entropy_error(np.array(y1),np.array(t)))


