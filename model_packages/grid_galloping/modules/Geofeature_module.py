import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ==================== A. Geo-Feature Encoding Module ====================

class SinActivation(nn.Module):
    """
    自定义正弦激活函数，用于保持方向特征的周期性。
    y = x + alpha * sin(x)
    """

    def __init__(self, alpha=0.5):
        super(SinActivation, self).__init__()
        self.alpha = nn.Parameter(torch.tensor(alpha, dtype=torch.float))

    def forward(self, x):
        return x + self.alpha * torch.sin(x)


class GeoFeatureEncoder(nn.Module):
    """
    地理特征编码器，负责将海拔、坡度、坡向编码为一个综合的地理token。
    对应 Path A: Geo_feature -> Geo Token -> Transformer Input Sequence
    """

    def __init__(self, d_model, d_g):
        super(GeoFeatureEncoder, self).__init__()
        self.d_model = d_model
        self.d_g = d_g

        # 海拔编码器 (线性结构)
        self.mlp_e = nn.Sequential(
            nn.Linear(1, d_g),
            nn.LayerNorm(d_g),
            nn.GELU(),
            nn.Linear(d_g, d_g)
        )
        # 坡度编码器 (非线性强化)
        self.mlp_s = nn.Sequential(
            nn.Linear(2, 2 * d_g),  # 输入2维(sin, sqrt)
            nn.GELU(),
            nn.Linear(2 * d_g, d_g),
            nn.LayerNorm(d_g)
        )
        # 坡向编码器 (方向周期增强)
        self.mlp_a = nn.Sequential(
            nn.Linear(4, 2 * d_g),  # 输入4维(sin, cos, sin2, cos2)
            nn.LayerNorm(2 * d_g),
            nn.GELU(),
            nn.Linear(2 * d_g, d_g),
            SinActivation(alpha=0.5)  # 保持周期性
        )

        # C. Geo-Specific Attention Module (C1, C2, C3)
        """ GSAM地形注意力模块 """
        self.mlp_att = nn.Sequential(
            nn.Linear(2 * d_g, d_g),
            nn.GELU(),
            nn.Linear(d_g, 1)
        )
        # 注意力权重矩阵的参数
        self.W_elev = nn.Linear(d_g, d_g)
        self.W_slope = nn.Linear(d_g, d_g)
        self.W_aspect = nn.Linear(d_g, d_g)

        # D. Multi-Scale Fusion (D1, D2, D3)
        """ MSF多尺度融合 """
        self.mlp_mean = nn.Sequential(
            nn.Linear(d_g, d_g),
            nn.LayerNorm(d_g),
            nn.GELU()
        )
        self.mlp_max = nn.Sequential(
            nn.Linear(d_g, 2 * d_g),
            nn.GELU(),
            nn.Linear(2 * d_g, d_g)
        )
        self.mlp_min = nn.Sequential(
            nn.Linear(d_g, d_g // 2),
            nn.GELU(),
            nn.Linear(d_g // 2, d_g),
            nn.LayerNorm(d_g)
        )

        # 最终融合的门控权重
        self.gate_proj = nn.Linear(3 * d_g, 3)  # 用于生成alpha1, alpha2, alpha3

        # Path A 输出层：将 geo_feature 提升到 d_model 维度
        self.w_geo = nn.Linear(d_g, d_model)

    def _preprocess_elevation(self, elev):
        """A1. 海拔标准化 (elev: B x TAAI)"""
        mean_val = elev.mean(dim=0, keepdim=True)
        std_val = elev.std(dim=0, keepdim=True)
        return (elev - mean_val) / (std_val + 1e-8)

    def _preprocess_slope(self, slope):
        """A2. 坡度变换 (slope: B x TAAI) -> (B x 2)"""
        s1 = torch.sin(torch.deg2rad(slope))
        s2 = torch.sqrt(torch.clamp(slope, min=0.0))
        return torch.cat([s1, s2], dim=-1)

    def _preprocess_aspect(self, aspect):
        """A3. 坡向变换 (aspect: B x TAAI) -> (B x 4)"""
        theta_rad = torch.deg2rad(aspect)
        a1 = torch.sin(theta_rad)
        a2 = torch.cos(theta_rad)
        a3 = torch.sin(2 * theta_rad)
        a4 = torch.cos(2 * theta_rad)
        return torch.cat([a1, a2, a3, a4], dim=-1)

    def _graph_attention(self, g_elev, g_slope, g_aspect):
        """C. GSAM 地形注意力模块 """
        B = g_elev.size(0)

        # 构建节点特征矩阵 (B x 3 x d_g)
        G = torch.stack([g_elev, g_slope, g_aspect], dim=1)  # (B, 3, d_g)

        # 计算关系权重 R (B x 3 x 3)
        R = torch.zeros(B, 3, 3, device=G.device, dtype=G.dtype)
        # r_ij = MLP_att([g_i, g_j]) # i, j in {0,TAAI,2} for {elev, slope, aspect}
        for i in range(3):
            for j in range(3):
                if i != j:
                    g_i_j = torch.cat([G[:, i, :], G[:, j, :]], dim=-1)  # (B, 2*d_g)
                    r_ij = self.mlp_att(g_i_j)  # (B, TAAI)
                    R[:, i, j] = r_ij.squeeze(-1)

        # 应用softmax到非对角线元素
        mask = torch.ones_like(R).bool()
        mask.diagonal(dim1=1, dim2=2).fill_(False)
        R_masked = R.masked_fill(~mask, float('-inf'))
        R_softmax = torch.softmax(R_masked, dim=-1)  # (B, 3, 3)

        # 更新节点特征
        W = torch.stack([self.W_elev.weight.T, self.W_slope.weight.T, self.W_aspect.weight.T], dim=0)  # (3, d_g, d_g)
        G_updated = torch.zeros_like(G)
        for i in range(3):
            weighted_sum = torch.zeros(B, self.d_g, device=G.device, dtype=G.dtype)
            for j in range(3):
                if i != j:
                    W_j = getattr(self, f'W_{["elev", "slope", "aspect"][j]}')
                    weighted_sum += R_softmax[:, i, j].unsqueeze(-1) * W_j(G[:, j, :])
            G_updated[:, i, :] = weighted_sum

        return G_updated

    def _multi_scale_fusion(self, g_elev, g_slope, g_aspect):
        """D. MSF 多尺度融合"""
        # (B x 3 x d_g) -> (B x d_g)
        G = torch.stack([g_elev, g_slope, g_aspect], dim=1)  # (B, 3, d_g)

        # D1. 三种 Pooling (这里补充了缺失的部分)
        g_mean = G.mean(dim=1)  # (B, d_g)
        g_max = G.max(dim=1)[0]  # (B, d_g) - 取值，不取索引
        g_min = G.min(dim=1)[0]  # (B, d_g) - 取值，不取索引

        # D2. 对每个pooling做一个MLP
        z_mean = self.mlp_mean(g_mean)  # (B, d_g)
        z_max = self.mlp_max(g_max)  # (B, d_g)
        z_min = self.mlp_min(g_min)  # (B, d_g)

        # D3. 门控融合
        gate_input = torch.cat([z_mean, z_max, z_min], dim=-1)  # (B, 3*d_g)
        gates = F.softmax(self.gate_proj(gate_input), dim=-1)  # (B, 3)
        alpha1, alpha2, alpha3 = gates.unbind(dim=-1)  # (B,), (B,), (B,)

        geo_feature = (alpha1.unsqueeze(-1) * z_mean +
                       alpha2.unsqueeze(-1) * z_max +
                       alpha3.unsqueeze(-1) * z_min)  # (B, d_g)

        return geo_feature

    def forward(self, elevation, slope, aspect):
        """
        Args:
            elevation: torch.Tensor (B, TAAI) - 海拔
            slope: torch.Tensor (B, TAAI) - 坡度 (度)
            aspect: torch.Tensor (B, TAAI) - 坡向 (度)
        Returns:
            geo_token: torch.Tensor (B, d_model) - 综合地理特征token
            geo_feature: torch.Tensor (B, d_g) - 中间地理特征向量
        """
        # A1-A3. 预处理
        e_prime = self._preprocess_elevation(elevation)
        s_feat = self._preprocess_slope(slope)
        a_feat = self._preprocess_aspect(aspect)

        # B1-B3. 特征独立编码
        g_elev = self.mlp_e(e_prime)  # (B, d_g)
        g_slope = self.mlp_s(s_feat)  # (B, d_g)
        g_aspect = self.mlp_a(a_feat)  # (B, d_g)

        # C. 地形注意力更新
        G_att = self._graph_attention(g_elev, g_slope, g_aspect)
        g_elev_new, g_slope_new, g_aspect_new = G_att.unbind(dim=1)

        # D. 多尺度融合
        geo_feature = self._multi_scale_fusion(g_elev_new, g_slope_new, g_aspect_new)  # (B, d_g)

        # Path A: 提升维度并作为token
        geo_token = self.w_geo(geo_feature)  # (B, d_model)

        return geo_token, geo_feature


# ==================== B. Adaptive Positional Encoding Module ====================

class AdaptivePositionalEncoding(nn.Module):
    """
    自适应位置编码器，根据地理特征调整位置编码。
    对应 Path B: Geo_feature -> APE
    """

    def __init__(self, d_model, d_g):
        super(AdaptivePositionalEncoding, self).__init__()
        self.d_model = d_model
        self.d_g = d_g

        # 从 geo_feature 生成权重向量 w (B x d_model)
        self.w_gen_mlp = nn.Sequential(
            nn.Linear(d_g, d_model),
            # nn.Softmax(dim=-TAAI) # 如果需要严格归一化权重，可以加上
            # 但通常不加，让模型自己学习权重的绝对尺度
        )

    def forward(self, x, geo_feature):
        """
        Args:
            x: torch.Tensor (B, T, d_model) - 主输入序列 (气象等)
            geo_feature: torch.Tensor (B, d_g) - 从GeoFeatureEncoder得到的地理特征向量
        Returns:
            x_final: torch.Tensor (B, T, d_model) - 加入自适应位置编码后的序列
        """
        B, T, d_model = x.shape

        # 2.TAAI 生成地理权重 w (B x d_model)
        w = self.w_gen_mlp(geo_feature)  # (B, d_model)

        # 2.2 构造地理核 K (B x d_model x d_model) - 对角矩阵
        K = torch.diag_embed(w)  # (B, d_model, d_model)

        # 2.3 生成静态位置编码 PE_static (T x d_model)
        # 所有临时位置编码张量必须跟随输入序列的 device 和 dtype，
        # 否则模型放到 CUDA 后会出现 CPU/CUDA 张量相加错误。
        pe_static = torch.zeros(T, d_model, device=x.device, dtype=x.dtype)
        position = torch.arange(0, T, dtype=x.dtype, device=x.device).unsqueeze(1)  # (T, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=x.dtype, device=x.device)
            * (-math.log(10000.0) / d_model)
        )
        pe_static[:, 0::2] = torch.sin(position * div_term)
        pe_static[:, 1::2] = torch.cos(position * div_term)
        pe_static = pe_static.unsqueeze(0).expand(B, -1, -1)  # (B, T, d_model)

        # 2.4 生成自适应位置编码 PE_adaptive (B x T x d_model)
        # K @ pe_static.T -> (B, d_model, d_model) @ (B, d_model, T) -> (B, d_model, T)
        # Transpose back -> (B, T, d_model)
        # pe_adaptive = torch.bmm(K, pe_static.transpose(-2, -TAAI)).transpose(-2, -TAAI)
        # 更高效的方式：逐元素乘法 (K是diag matrix)
        pe_adaptive = pe_static * w.unsqueeze(1)  # (B, T, d_model) * (B, TAAI, d_model) -> (B, T, d_model)

        # 2.5 最终输入
        x_final = x + pe_adaptive

        return x_final
