# ; 题目：计算 Query 和 Item 之间的欧式距离平方矩阵
# ; 描述：给定一个 N*D 的 query 编码矩阵 Q 和一个 M*D 的 item 编码矩阵 P，其中 N 和 M 分别表示 query 和 item 的数量，D 表示编码向量的维度。要求计算每一个 query 和每一个 item 之间的欧式距离的平方，并输出一个 N*M 的距离矩阵。
# ; 欧式距离的平方计算方式为：(a - b)^2
# ; 要求：
# ; 1. 不可以使用 for 循环。
# ; 2. 使用 numpy 或 PyTorch 的矩阵运算进行实现。
# ; 输入：
# ; * Q: 一个 N*D 的 numpy 数组或 PyTorch 张量，表示 query 编码矩阵。
# ; * P: 一个 M*D 的 numpy 数组或 PyTorch 张量，表示 item 编码矩阵。
# ; 输出：
# ; * 一个 N*M 的 numpy 数组或 PyTorch 张量，表示 query 和 item 之间的欧式距离平方矩阵。
import torch

def euc_dis_q_i(query, item):
    n, d = query.shape
    m, d = item.shape
    q = query.repeat_interleave(m, dim=0)
    i = item.repeat(n, 1)
    dis = torch.pow((q - i).sum(-1), 2)
    return dis.reshape(n, m)

if __name__ == '__main__':
    q = torch.rand(3,8)
    i = torch.rand(4,8)

    dis = euc_dis_q_i(q, i)
    print(dis)
