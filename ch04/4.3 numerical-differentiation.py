import numpy as np
import matplotlib.pylab as plt
# 导数
def numerical_diff(f, x): # 以x为中心，计算两边的差分
    h = 1e-4
    return (f(x+h) - f(x-h)) / (2*h) # 以x为中心，计算两边的差分

def function_1(x):
    return 0.01*x**2 + 0.1*x

x = np.arange(0.0, 20.0, 0.1)
y = function_1(x)
plt.xlabel("x")
plt.ylabel("f(x)")
plt.plot(x, y)
plt.show()

# 偏导,梯度
def function_2(x):
    return x[0]**2 + x[1]**2
def numerical_gradient(f, x):
    h = 1e-4
    grad =np.zeros_like(x)
    for idx in range(x.size):
        temp_val = x[idx]
        x[idx] = temp_val + h
        fxh1 = f(x)
        x[idx] = temp_val - h
        fxh2 = f(x)
        grad[idx] = (fxh1 - fxh2) / (2*h)
        
        x[idx] = temp_val
    return grad