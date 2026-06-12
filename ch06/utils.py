import numpy as np

def smooth_curve(x):       # 这个函数用于平滑曲线
    window_len = 11
    s = np.r_[x[window_len-1:0:-1], x, x[-1:-window_len:-1]]    # 数组拼接，将[]内的三个数组进行横向拼接在一起，左侧镜像+原始信号+右侧镜像
    w = np.kaiser(window_len, 2)    # 设计一个长度为11的钟形kaiser窗
    y = np.convolve(w/w.sum(), s, mode='valid')     # w/w.sum()进行窗口的权重归一化，s在这个窗口上进行滑动相乘

    return y[5:len(y)-5]   # 切除多余边角料，滑动相乘之后长度变为L+10

def shuffle_dataset(x, t):   # 这个函数用于打乱数据集,x表示输入数据，t表示标签数据,输入数据二维即表示之前Affine层的输入，四维即表示第七章CNN的输入
    permutation = np.random.permutation(x.shape[0])  # 生成从0到x.shape[0]的随机排列,返回的是numpy数组
    x = x[permutation,:] if x.ndim == 2 else x[permutation,:,:,:]   # 输入数据为二维时，第一个参数 permutation 作用于第一维（行）。它会按照的顺序重新排列所有的行； 第二个参数表示保留该行所有的列（特征）不动。
    t = t[permutation]

    return x, t