# 梯度法寻找损失函数的最小值
# 梯度方向指向函数上升的方向，因此沿着梯度的反方向更新参数，就可以使损失函数的值下降。
import numpy as np
def numerical_diff(f, x):
    h = 1e-4
    grad = np.zeros_like(x)
    for idx in range(x.size):
        temp_val = x[idx]
        x[idx] = temp_val + h
        fxh1 = f(x)
        x[idx] = temp_val - h
        fxh2 = f(x)
        grad[idx] = (fxh1 - fxh2) / (2*h)
        x[idx] = temp_val
    return grad

def gradient_descent(f, init_x, lr=0.01, step_num=100):
    x = init_x
    for i in range(step_num):
        grad = numerical_diff(f, x)
        x -= lr * grad
    return x

def function_2(x):
    return x[0]**2 + x[1]**2
init_x = np.array([-3.0, 4.0])
print(gradient_descent(function_2, init_x=init_x, lr=0.1, step_num=100))