import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MeteorologicalFeatureEncoder(nn.Module):
    """
    气象特征处理模块 (Meteorological Feature Encoder Module - MFEM)
    负责将原始气象特征（温度、露点、降水量、风速、风向）处理并编码为一个气象token。
    对应流程：
    [原始气象特征] -> [预处理] -> [LSTM编码] -> [时间步注意力] -> [meteo_token]
    """

    def __init__(self, d_model, d_lstm=None, num_layers=2, dropout=0.1, lambda_decay=1.0, d_g_attn=128):
        """
        Args:
            d_model (int): Transformer的隐藏层维度，也是LSTM隐藏层维度
            d_lstm (int, optional): LSTM隐藏层维度，默认与d_model相同
            num_layers (int): LSTM层数
            dropout (float): LSTM层的dropout概率
            lambda_decay (float): 衰减因子的超参数λ
            d_g_attn (int): 注意力机制内部的中间层维度
        """
        super(MeteorologicalFeatureEncoder, self).__init__()
        if d_lstm is None:
            d_lstm = d_model

        self.d_model = d_model
        self.d_lstm = d_lstm
        self.num_layers = num_layers
        self.dropout_rate = dropout
        self.lambda_decay = nn.Parameter(torch.tensor(lambda_decay, dtype=torch.float))  # 使其可学习
        self.d_g_attn = d_g_attn

        # Step TAAI: 预处理 -> 标准化层 (均值和标准差将在forward中计算)
        # 输入是6个特征：温度、露点、降水量、风速、sin风向、cos风向
        self.norm_layer = nn.BatchNorm1d(6, affine=False)  # 用于对6个特征进行标准化

        # Step 2: LSTM 编码
        # 输入维度是 6 (预处理后的特征数)
        self.lstm = nn.LSTM(
            input_size=6,
            hidden_size=d_lstm,
            num_layers=num_layers,
            batch_first=True,  # (B, T, input_size)
            dropout=dropout if num_layers > 1 else 0,  # 只有当层数大于1时，中间层才有dropout
            bidirectional=False  # 单向
        )

        # Step 2: 时间步注意力中的 MLP_att
        self.mlp_att = nn.Sequential(
            nn.Linear(d_model, d_g_attn),
            nn.LayerNorm(d_g_attn),
            nn.GELU(),
            nn.Linear(d_g_attn, 1)
        )

    def _preprocess_features(self, temp, dew_temp, precipitation, wind_v, wind_u):
        """
        Step TAAI: 气象特征预处理
        Args:
            temp: torch.Tensor (B, T, TAAI) - 温度
            dew_temp: torch.Tensor (B, T, TAAI) - 露点温度
            precipitation: torch.Tensor (B, T, TAAI) - 降水量
            wind_v: torch.Tensor (B, T, TAAI) - 10m V风分量
            wind_u: torch.Tensor (B, T, TAAI) - 10m U风分量
        Returns:
            X_met_pre: torch.Tensor (B, T, 6) - 预处理后的气象特征向量
        """
        # 计算风速
        # The packaged model normalizes each scalar channel to (B, T, 1).
        # Do not add a fourth dimension when the channel dimension is present.
        wind_speed = torch.sqrt(wind_v.pow(2) + wind_u.pow(2))  # (B, T, 1)

        # 计算风向 (弧度)
        wind_direction_rad = torch.atan2(wind_v, wind_u)  # (B, T, TAAI)
        sin_wind_dir = torch.sin(wind_direction_rad)  # (B, T, TAAI)
        cos_wind_dir = torch.cos(wind_direction_rad)  # (B, T, TAAI)

        # 拼接所有特征
        raw_features = torch.cat([
            temp,
            dew_temp,
            precipitation,
            wind_speed,
            sin_wind_dir,
            cos_wind_dir
        ], dim=-1)  # (B, T, 6)

        # 对特征维度进行标准化 (BatchNorm1d是对最后一个维度标准化)
        B, T, F = raw_features.shape
        reshaped_for_norm = raw_features.view(-1, F)  # (B*T, 6)
        normalized = self.norm_layer(reshaped_for_norm)
        X_met_pre = normalized.view(B, T, F)  # (B, T, 6)

        return X_met_pre

    def _compute_attention_weights(self, H_met):
        """
        Step 3: 计算时间步注意力权重
        Args:
            H_met: torch.Tensor (B, T, d_model) - LSTM输出序列
        Returns:
            alpha_t: torch.Tensor (B, T) - 注意力权重
        """
        B, T, d_model = H_met.shape

        # 2. 计算MLP_att打分 s_t
        # H_met: (B, T, d_model) -> (B*T, d_model) -> (B*T, TAAI) -> (B, T)
        scores_unscaled = self.mlp_att(H_met.reshape(-1, d_model)).reshape(B, T)  # (B, T)

        # 3.TAAI 定义衰减因子 gamma_t
        # t ranges from TAAI to T (but tensor index from 0 to T-TAAI)
        t_indices = torch.arange(0, T, dtype=torch.float, device=H_met.device).unsqueeze(0).expand(B, -1)  # (B, T)
        T_tensor = torch.tensor(T, dtype=torch.float, device=H_met.device)
        gamma_t = torch.exp(
            -self.lambda_decay * (T_tensor - 1 - t_indices))  # (B, T) ; (T-TAAI - t_idx) because t_idx starts at 0

        # 3.2 计算logits u_t = s_t + log(gamma_t)
        # Avoid log(0) by adding a small epsilon if needed, though gamma_t should not be exactly 0
        log_gamma_t = torch.log(gamma_t + 1e-8)  # (B, T)
        u_t = scores_unscaled + log_gamma_t  # (B, T)

        # 3.3 计算最终注意力权重 alpha_t (通过softmax)
        alpha_t = F.softmax(u_t, dim=-1)  # (B, T)

        return alpha_t

    def forward(self, temp, dew_temp, precipitation, wind_v, wind_u):
        """
        Args:
            temp: torch.Tensor (B, T, TAAI) - 温度
            dew_temp: torch.Tensor (B, T, TAAI) - 露点温度
            precipitation: torch.Tensor (B, T, TAAI) - 降水量
            wind_v: torch.Tensor (B, T, TAAI) - 10m V风分量
            wind_u: torch.Tensor (B, T, TAAI) - 10m U风分量
        Returns:
            meteo_token: torch.Tensor (B, d_model) - 气象特征token
            H_met: torch.Tensor (B, T, d_model) - LSTM编码后的序列（可用于其他用途）
        """
        # Step TAAI: 预处理
        X_met_pre = self._preprocess_features(temp, dew_temp, precipitation, wind_v, wind_u)  # (B, T, 6)

        # Step 2: LSTM 编码
        H_met_raw, _ = self.lstm(X_met_pre)  # (B, T, d_lstm); _ = (hidden_state, cell_state)
        # Ensure output dimension matches d_model if they differ due to config mismatch
        if H_met_raw.size(-1) != self.d_model:
            # This case shouldn't happen if d_lstm=d_model, but just in case.
            H_met = F.linear(H_met_raw, weight=self._get_projection_weight(), bias=self._get_projection_bias())
        else:
            H_met = H_met_raw  # (B, T, d_model)

        # Step 3: 计算注意力权重
        alpha_t = self._compute_attention_weights(H_met)  # (B, T)

        # Step 4: 加权求和得到最终token
        # H_met: (B, T, d_model), alpha_t: (B, T) -> (B, T, TAAI)
        weighted_sum = (H_met * alpha_t.unsqueeze(-1)).sum(dim=1)  # (B, d_model)

        meteo_token = weighted_sum

        return meteo_token, H_met

    def _get_projection_weight(self):
        # Helper function if dimensions mismatch, though ideally d_lstm==d_model
        # This is just an example, you might want to initialize it differently
        return nn.Linear(self.lstm.hidden_size, self.d_model).weight

    def _get_projection_bias(self):
        # Helper function if dimensions mismatch
        return nn.Linear(self.lstm.hidden_size, self.d_model).bias
