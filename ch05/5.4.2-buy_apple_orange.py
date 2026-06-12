from MulLayer_And_AddLayer import MulLayer, AddLayer  # 导入模块时，python会先把这个文件全部运行一遍

apple_single_price = 100
apple_num = 2

orange_single_price = 150
orange_num = 3

tax_precentage = 1.1

mul_apple_layer = MulLayer()
mul_orange_layer = MulLayer()
mul_tax_layer = MulLayer()

add_apple_orange_layer = AddLayer()

# 前向传播过程
apple_price = mul_apple_layer.forward(apple_single_price, apple_num)
orange_price = mul_orange_layer.forward(orange_single_price, orange_num)

add_price = add_apple_orange_layer.forward(apple_price, orange_price)

total_price = mul_tax_layer.forward(add_price, tax_precentage)

# 反向传播计算导数
dprcie = 1
dall_price, dtax = mul_tax_layer.backward(dprcie)
d_apple_price, d_orange_price = add_apple_orange_layer.backward(dall_price)
d_orange, d_orange_num = mul_orange_layer.backward(d_orange_price)
d_apple, d_apple_num = mul_apple_layer.backward(d_apple_price)

print(total_price)
print(d_apple_num, d_apple, d_orange, d_orange_num, dtax)
