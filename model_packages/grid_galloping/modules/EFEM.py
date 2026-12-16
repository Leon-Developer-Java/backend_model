import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class EngineeringFeatureEncoder(nn.Module):
    """
    工程特征处理模块 (Engineering Feature Encoder Module - EFEM)
    负责将原始工程特征（导线直径、线路总长、舞动区段长度、跨距、覆冰厚度、攻角的正弦、攻角的余弦）处理并编码为一个工程token。
    对应流程：
    [原始工程特征] -> [预处理] -> [线性编码] -> [eng_token]
    """

    def __init__(self, d_model, use_precomputed_stats=False, stats_mean=None, stats_std=None):
        """
        Args:
            d_model (int): Transformer的隐藏层维度
            use_precomputed_stats (bool): 是否使用预计算的均值和标准差进行标准化
            stats_mean (torch.Tensor, optional): 预计算的均值向量 (7,)，对应7个预处理后的特征
            stats_std (torch.Tensor, optional): 预计算的标准差向量 (7,)，对应7个预处理后的特征
        """
        super(EngineeringFeatureEncoder, self).__init__()
        self.d_model = d_model
        self.use_precomputed_stats = use_precomputed_stats

        # 如果使用预计算的统计量，需要存储它们
        if use_precomputed_stats:
            if stats_mean is None or stats_std is None:
                raise ValueError("stats_mean and stats_std must be provided if use_precomputed_stats is True.")
            self.register_buffer('stats_mean', stats_mean)
            self.register_buffer('stats_std', stats_std)
        else:
            # 否则在forward中动态计算（仅在训练时）
            self.stats_mean = None
            self.stats_std = None

        # Step 2: 工程特征线性编码 (Linear -> GELU -> LayerNorm)
        # 输入维度是 7 (d_norm, L_total_norm, L_gallop_norm, span_norm, h_ice_norm, sinθ, cosθ)
        self.encoding_layer = nn.Sequential(
            nn.Linear(7, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model)
        )

    def _preprocess_features(self, d, L_total, L_gallop, span, h_ice, theta):
        """
        Step TAAI: 工程特征预处理
        Args:
            d: torch.Tensor (B, TAAI) - 导线直径 (mm)
            L_total: torch.Tensor (B, TAAI) - 线路总长 (km)
            L_gallop: torch.Tensor (B, TAAI) - 舞动区段长度 (km)
            span: torch.Tensor (B, TAAI) - 跨距 (m)
            h_ice: torch.Tensor (B, TAAI) - 覆冰厚度 (mm)
            theta: torch.Tensor (B, TAAI) - 攻角 (度)
        Returns:
            X_eng_pre: torch.Tensor (B, 7) - 预处理后的工程特征向量
        """
        B = d.size(0)

        # (TAAI) 单位统一
        d_m = d / 1000.0  # mm -> m
        L_total_m = L_total * 1000.0  # km -> m
        L_gallop_m = L_gallop * 1000.0  # km -> m
        h_ice_m = h_ice / 1000.0  # mm -> m
        # span 已是 m，无需转换

        # (2) 数值标准化 (标量类工程量)
        scalar_features = torch.cat([
            d_m,
            L_total_m,
            L_gallop_m,
            span,
            h_ice_m
        ], dim=-1)  # (B, 5)

        # 计算标准化参数
        if self.use_precomputed_stats:
            mean_val = self.stats_mean[:5].unsqueeze(0)  # (TAAI, 5)
            std_val = self.stats_std[:5].unsqueeze(0)  # (TAAI, 5)
        else:
            # 动态计算，适用于训练阶段
            mean_val = scalar_features.mean(dim=0, keepdim=True)  # (TAAI, 5)
            std_val = scalar_features.std(dim=0, keepdim=True)  # (TAAI, 5)

        scalar_features_norm = (scalar_features - mean_val) / (std_val + 1e-8)

        # (2) 攻角变量周期化处理
        theta_rad = torch.deg2rad(theta)  # (B, TAAI)
        sin_theta = torch.sin(theta_rad)  # (B, TAAI)
        cos_theta = torch.cos(theta_rad)  # (B, TAAI)

        # (3) 拼接所有预处理特征
        X_eng_pre = torch.cat([
            scalar_features_norm,  # (B, 5)
            sin_theta,  # (B, TAAI)
            cos_theta  # (B, TAAI)
        ], dim=-1)  # (B, 7)

        return X_eng_pre

    def forward(self, d, L_total, L_gallop, span, h_ice, theta):
        """
        Args:
            d: torch.Tensor (B, TAAI) - 导线直径 (mm)
            L_total: torch.Tensor (B, TAAI) - 线路总长 (km)
            L_gallop: torch.Tensor (B, TAAI) - 舞动区段长度 (km)
            span: torch.Tensor (B, TAAI) - 跨距 (m)
            h_ice: torch.Tensor (B, TAAI) - 覆冰厚度 (mm)
            theta: torch.Tensor (B, TAAI) - 攻角 (度)
        Returns:
            eng_token: torch.Tensor (B, d_model) - 工程特征token
        """
        # Step TAAI: 预处理
        X_eng_pre = self._preprocess_features(d, L_total, L_gallop, span, h_ice, theta)  # (B, 7)

        # Step 2: 线性编码
        eng_token = self.encoding_layer(X_eng_pre)  # (B, d_model)

        return eng_token
