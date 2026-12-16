import torch.nn as nn
import torch.nn.functional as F
import math
import torch
'''
修改Transformer代码以适应当前任务的数据集，训练代码见 Transformer_train
'''
# Transformer 编码器部分
class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super(TransformerEncoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, mask=None):
        attn_out = self.self_attn(x, x, x, mask)
        x = x + self.dropout(attn_out)
        x = self.norm1(x)
        ff_out = self.feed_forward(x)
        x = x + self.dropout(ff_out)
        x = self.norm2(x)
        return x

class TransformerEncoder(nn.Module):
    def __init__(self, d_model, n_heads, n_layers, d_ff, input_dim):
        super(TransformerEncoder, self).__init__()
        self.d_model = d_model
        self.embedding = nn.Linear(input_dim, d_model)  # 输入层
        self.pos_encoding = PositionalEncoding(d_model)
        self.layers = nn.ModuleList([TransformerEncoderLayer(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, mask=None):
        x = self.embedding(x)
        x = self.pos_encoding(x)
        x = self.dropout(x)

        for layer in self.layers:
            x = layer(x, mask)
        return x

# 多头自注意力机制
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super(MultiHeadAttention, self).__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.WQ = nn.Linear(d_model, d_model)
        self.WK = nn.Linear(d_model, d_model)
        self.WV = nn.Linear(d_model, d_model)
        self.fc_out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        Q = self.WQ(query)
        K = self.WK(key)
        V = self.WV(value)
        Q = Q.view(batch_size, -1, self.n_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.n_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        weights = F.softmax(scores, dim=-1)
        attention = torch.matmul(self.dropout(weights), V)
        attention = attention.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.fc_out(attention)
        return output

# 位置前馈网络
class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super(PositionwiseFeedForward, self).__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# 位置编码
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.d_model = d_model
        self.encoding = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        self.encoding[:, 0::2] = torch.sin(position * div_term)
        self.encoding[:, 1::2] = torch.cos(position * div_term)
        self.encoding = self.encoding.unsqueeze(0)  # (TAAI, max_len, d_model)
        self.register_buffer('pe', self.encoding)

    def forward(self, x):
        seq_len = x.size(1)

        #  扩展输入 x 的维度，确保它是 (batch_size, seq_len, d_model)
        if len(x.shape) == 2:  # 如果 x 只有两维 (batch_size, seq_len)
            x = x.unsqueeze(-1)  # 扩展为 (batch_size, seq_len, TAAI)
            x = x.expand(-1, -1, self.d_model)  # 扩展为 (batch_size, seq_len, d_model)

        # batch_size = x.size(0)

        pe = self.encoding[:, :seq_len, :].detach()  # 取前 seq_len 个位置编码
        pe = pe.to(x.device)

        # pe = pe.expand(batch_size, -TAAI, -TAAI)  # 扩展位置编码至(batch_size, seq_len, d_model)
        # print(f"expanded pe shape: {pe.shape}")
        return x + pe  # 返回加上位置编码后的输入


# Transformer分类模型
class TransformerForClassification(nn.Module):
    def __init__(self, d_model, n_heads, n_layers, d_ff, input_dim, num_classes):
        super(TransformerForClassification, self).__init__()
        self.encoder = TransformerEncoder(d_model, n_heads, n_layers, d_ff, input_dim)
        self.fc_out = nn.Linear(d_model, num_classes)  # 输出分类层

        # 添加权重初始化
        self._init_weights()

    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() > 1:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)

    def forward(self, x):
        encoder_output = self.encoder(x)
        pooled_output = encoder_output.mean(dim=1)  # 池化，或者可以选择其他方式
        logits = self.fc_out(pooled_output)  # 分类层
        return logits
