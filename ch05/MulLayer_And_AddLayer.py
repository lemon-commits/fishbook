class MulLayer:
    def __init__(self): # 初始化实例变量x和y，保存正向传播时的输入值
        self.x = None
        self.y = None
    def forward(self, x, y):  #表示前向传播
        self.x = x
        self.y = y
        out = x * y
        return out
    def backward(self, dout):
        dx = dout * self.y
        dy = dout * self.x  # 翻转操作
        return dx, dy
class AddLayer:
    def __init__(self):
        pass
    def forward(self, x, y):
        out = x + y
        return out
    def backward(self, dout):
        dx = dout * 1
        dy = dout * 1
        return dx, dy
    

if __name__ == "__main__":   # 确保导入模块的时候，不会运行这个代码，只有作为主文件时才会运行
    apple_single_price = 100
    apple_num = 2
    tax = 1.1
    
    mul_apple_layer = MulLayer() # 初始价格
    mul_tax_layer = MulLayer()  #加税之后的价格


    # 前向传播
    apple_price = mul_apple_layer.forward(apple_single_price, apple_num)
    total_price = mul_tax_layer.forward(apple_price, tax)  # 这里运行完之后参数自动保存了
    print(total_price)

    # 反向传播
    dprice = 1
    dapple_price, dtax = mul_tax_layer.backward(dprice)
    print(dapple_price, dtax)