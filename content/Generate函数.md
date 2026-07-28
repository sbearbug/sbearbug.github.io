#工程
```python
  
import torch  
import torchvision  
from torchvision import datasets, transforms  
import matplotlib.pyplot as plt  
import numpy as np  
from torch.utils.data import DataLoader  
from torch.nn import functional as F  
  
  
def generate(model, start_text, length, device, char_to_id, id_to_char,seq_len, temperature):  
    model.eval() #把模型调到评估模式  
    ids = [char_to_id[c] for c in start_text] #把给出的起始文字都转换成字符编号  
    #think 把Python数组转换成PyTorch的张量？但为什么下面的代码会出现第二个维度？  
    #answer torch.tensor([ids])由于里面套了一层[]，变成了[[ids]]，这样形状就变成了(1,len(ids))的二维张量  
    #       而不是向量，这里的1是batch_size。由于pytorch的模型输入始终需要一个batch_size的维度，所以必须加上。  
    #       因此这里的效果相当于先创建一个一维张量，再在第零维插入一个维度，但这个写法更加简洁一点  
    inp = torch.tensor([ids], dtype=torch.long).to(device)  
  
    with torch.no_grad(): #note 关闭PyTorch的梯度追踪  
        #迭代length次，即进行length次预测，生成length长度的文字  
        for _ in range(length):  
            #think 取第一个维度的全部和第二个维度的倒数五十个？但这两个维度是什么？  
            #answer 取第一个维度的全部相当于保留batch_size维,随后取训练时所用的上下文长度，只取最后的seq_len个字符  
            #       如果字符长度小于seq_len，就取当前总字符长度（下记为s_l）  
            #       此时把这个二维张量喂给模型，得到一个三维输出output，形状为(1,s_l,vocab_size)，即，  
            #       一个样本，s_l个位置，每个位置输出vocab_size个概率  
            #note 此处的输出是和train模块一样的错一位  
            output = model(inp[:, -seq_len:])  
            #think 这里是把最后一个字符的所有概率取出来除以temperature？而temperature小于1时，所有概率都除以  
            #      temperature后再softmax，会使那些原本发生概率小的情况概率变大，原本大的变小，增加随机性？因  
            #      为softmax是非线性的，所以我如此猜测原理  
            #answer 反了，temperature小于1，概率高的选中的概率更高，模型更加保守  
            logits = output[:, -1, :] / temperature  
            #对最后一个维度，也就是概率维度进行softmax之后得到总值为1的概率张量  
            probs = F.softmax(logits, dim=-1)  
            next_id = torch.multinomial(probs, 1)#按概率随机采样并返回抽到的下标  
            #think 维度很奇怪？  
            #answer 沿着第二位拼接，也就是把新生成的字符拼接到原本的文本维度中作为下一轮的输入  
            inp = torch.cat([inp, next_id], dim=1)  
  
    return ''.join([id_to_char[i] for i in inp[0].tolist()])#把字符序号重新翻译回字符并挨个写入字符串，最后返回整个字符串

```

