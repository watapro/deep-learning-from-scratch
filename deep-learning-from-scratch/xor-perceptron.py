def AND_operation(x,y):
    return 1 if x and y else 0

def OR_operation(x,y):
    return 1 if x or y else 0

def NAND_operation(x,y):
    return 1 if not(x) or not(y) else 0

def XOR_operation(x,y):
    u = OR_operation(x,y)
    v = NAND_operation(x,y)
    return AND_operation(u,v)

#実際にXOR回路になっているか確かめる。
for i in range(2):
    for j in range(2):
        print(f"入力： {i,j} | 出力： {XOR_operation(i,j)}")

