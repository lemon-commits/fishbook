import numpy as np
def im2col(input_data, filter_h, filter_w, stride=1, pad=0):    # pad是填充
    N, C, H, W = input_data.shape
    out_h = (H + 2*pad - filter_h) // stride + 1 # 表示向下取整除
    out_w = (W + 2*pad - filter_w) // stride + 1
    img = np.pad(input_data, [(0,0), (0,0), (pad,pad), (pad, pad)], 'constant') # constant表示常量填充，默认是0填充
    col = np.zeros((N, C, filter_h, filter_w, out_h, out_w))  # 生成一个全零的六维数组，前四维是卷积核的尺寸，后两维是卷积核在输入数据上滑动时的输出尺寸
    
    for y in range(filter_h):   # 切片填充, 这里是在遍历卷积核的每一个位置
        y_max = y + stride*out_h
        for x in range(filter_w):
            x_max = x + stride*out_w
            col[:, :, y, x, :, :] = img[:, :, y:y_max:stride, x:x_max:stride] # 切片填充，y:y_max:stride表示从y开始到y_max结束，步长为stride
# 把卷积核第(y,x)位置碰到的元素全部提取出来，放到col的第(y,x)位置上，col的前两维是卷积核的尺寸，后两维是卷积核在输入数据上滑动时的输出尺寸
# 这两边实际上是可以相等的，都是四维数组，只不过col对应滤波器（y,x)的维度被压缩掉了    
    col = col.transpose(0, 4, 5, 1, 2, 3).reshape(N*out_h*out_w, -1)  # 行数变为N*out_h*out_w，列数变为C*filter_h*filter_w
    return col       

def col2im(col, input_shape, filter_h, filter_w, stride=1, pad=0):
    N, C, H, W = input_shape
    out_h = (H + 2*pad - filter_h)//stride + 1
    out_w = (W + 2*pad - filter_w)//stride + 1
    col = col.reshape(N, out_h, out_w, C, filter_h, filter_w).transpose(0, 3, 4, 5, 1, 2)

    img = np.zeros((N, C, H + 2*pad + stride - 1, W + 2*pad + stride - 1))
    for y in range(filter_h):
        y_max = y + stride*out_h
        for x in range(filter_w):
            x_max = x + stride*out_w
            img[:, :, y:y_max:stride, x:x_max:stride] += col[:, :, y, x, :, :]

    return img[:, :, pad:H + pad, pad:W + pad]