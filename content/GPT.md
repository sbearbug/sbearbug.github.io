#工程
```python
import torch  
from torch import nn  
import numpy as np  
import math  
from torch.nn import functional as F  
  
class DotProductAttention(nn.Module):  
    def __init__(self):  
        super().__init__()  
  
    def forward(self, Q, K, V):  
        d = Q.shape[-1]  
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(d)  
        # 因果掩码：上三角填负无穷，softmax 后变成 0  
        seq_len = scores.shape[-1]  
        mask = torch.triu(torch.ones(seq_len, seq_len, device=scores.device), diagonal=1).bool()  
        scores = scores.masked_fill(mask, float('-inf'))  
        return F.softmax(scores, dim=-1) @ V  
  
# @（torch.matmul)永远只把后面两个维度当成需要计算的，前面是组数，无论传多少维，之后进行二维矩阵运算  
  
class MultiHeadAttention(nn.Module):  
    def __init__(self, num_head, embed_dim, dropout):  
        super().__init__()  
        # 例如self.M=nn.Linear(dim,dim)实际上就是一层可学习的线性层，会创建一个dim×dim  
        # 大小的矩阵和一个dim维的偏置向量，里面的参数会在创建的时候直接初始化。在调用时        # 直接写self.M(X),实际上会返回 WX+b 这个矩阵，其中W是权重矩阵，b是偏置向量        self.W_q = nn.Linear(embed_dim, embed_dim)  
        self.W_v = nn.Linear(embed_dim, embed_dim)  
        self.W_k = nn.Linear(embed_dim, embed_dim)  
        self.W_o = nn.Linear(embed_dim, embed_dim)  
        self.num_head = num_head  
        self.head_dim = embed_dim // num_head  
        self.embed_dim = embed_dim  
        self.attention = DotProductAttention()  
        self.dropout = nn.Dropout(dropout)  
  
    def forward(self, X):  
        Q, K, V = self.W_q(X), self.W_k(X), self.W_v(X)  
        #Linear输出的张量是三维的，(B,seq_num,embed_dim)  
        B, seq_num, _ = Q.shape  
        #但是缩放点积注意力需要后面两维分别是seq_num, head_dim  
        #所以把embed_dim拆成num_head和head_dim放在两个维度，也就是用        #reshape转换成(B,seq_num,num_head,head_dim)的四维张量，随后        #互换最后两维，就能得到需要的张量        Q = Q.reshape(B, seq_num, self.num_head, self.head_dim).transpose(1, 2)  
        K = K.reshape(B, seq_num, self.num_head, self.head_dim).transpose(1, 2)  
        V = V.reshape(B, seq_num, self.num_head, self.head_dim).transpose(1, 2)  
        O = self.attention(Q, K, V)  
        #在结束之后，再让reshape自动把num_head和head_dim原样拼回去  
        O = O.transpose(1, 2).reshape(B, seq_num, self.embed_dim)  
        return self.dropout(self.W_o(O))  
  
  
class FFN(nn.Module):  
    def __init__(self, embed_dim, ffn_dim, dropout):  
        super().__init__()  
        self.layer1 = nn.Linear(embed_dim, ffn_dim)  
        self.layer2 = nn.Linear(ffn_dim, embed_dim)  
        self.gelu = nn.GELU()  
        self.dropout = nn.Dropout(dropout)  
  
    def forward(self, X):  
        X = self.gelu(self.layer1(X))  
        X = self.dropout(self.layer2(X))  
        return X  
  
  
class TransformerBlock(nn.Module):  
    def __init__(self, embed_dim, num_head, ffn_dim, dropout):  
        super().__init__()  
        self.normalize1 = nn.LayerNorm(embed_dim)  
        self.normalize2 = nn.LayerNorm(embed_dim)  
        self.m_attention = MultiHeadAttention(num_head, embed_dim, dropout)  
        self.ffn = FFN(embed_dim, ffn_dim, dropout)  
  
    def forward(self, X):  
        X = self.m_attention(self.normalize1(X)) + X  
        X = self.ffn(self.normalize2(X)) + X  
        return X  
  
  
class GPT(nn.Module):  
    def __init__(self, max_seq_len, embed_dim,  
                 ffn_dim, num_head, num_blocks, vocab_size, dropout):  
        super().__init__()  
        self.blocks = nn.Sequential(*[  
            TransformerBlock(embed_dim, num_head, ffn_dim, dropout)  
            for _ in range(num_blocks)  
        ])  
        self.embedding = nn.Embedding(vocab_size, embed_dim)  
        self.pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, embed_dim))  # patches+1个位置，每个位置一个128维向量  
        self.head = nn.Linear(embed_dim, vocab_size)  
        self.norm = nn.LayerNorm(embed_dim)  
        self.embed_dropout = nn.Dropout(dropout)  
  
    def forward(self, X):  
        X = self.embedding(X)  
        B = X.shape[0]  
        X = X + self.pos_embed[:, :X.shape[1], :]  
        X = self.embed_dropout(X)  
        X = self.blocks(X)  
        X = self.head(self.norm(X))  
        return X  
  
```
训练方法：[[trainGPT函数]]
生成文字的方法：[[Generate函数]]
