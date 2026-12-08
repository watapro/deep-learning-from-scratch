apple = 100
apple_num = 2
tax = 1.1

from ch05.layer_naive import *

mul_apple_layer = MulLayer()
mul_tax_layer = MulLayer()

#順伝搬
apple_price = mul_apple_layer.forward(apple,apple_num)
apple_price = mul_tax_layer.forward(apple_price, tax)
print(int(apple_price))

#逆伝搬
dprice = 1
dapple_price, dprice_tax = mul_tax_layer.backward(dprice)
dapple, dapple_num = mul_apple_layer.backward(dapple_price)
print(dapple, dapple_num, dprice_tax)

