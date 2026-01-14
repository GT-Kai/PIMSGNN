import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class GraphConvLayer(nn.Module):
    """图卷积层"""

    def __init__(self, in_features: int, out_features: int, dropout: float = 0.0):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 节点特征矩阵 [batch_size, num_nodes, in_features]
            adj: 邻接矩阵 [batch_size, num_nodes, num_nodes]
        Returns:
            输出特征矩阵 [batch_size, num_nodes, out_features]
        """
        # 归一化邻接矩阵
        adj_norm = self._normalize_adjacency(adj)

        # 图卷积: AXW
        support = torch.bmm(adj_norm, x)  # [batch, num_nodes, in_features]
        output = self.linear(support)  # [batch, num_nodes, out_features]

        return self.dropout(F.relu(output))

    def _normalize_adjacency(self, adj: torch.Tensor) -> torch.Tensor:
        """归一化邻接矩阵 (D^-0.5 * A * D^-0.5)"""
        batch_size, num_nodes, _ = adj.shape

        # 计算度矩阵
        degree = torch.sum(adj, dim=-1)  # [batch, num_nodes]

        # 避免除零
        degree = degree + 1e-8

        # 计算D^-0.5
        degree_sqrt_inv = 1.0 / torch.sqrt(degree)  # [batch, num_nodes]

        # 归一化
        adj_norm = adj * degree_sqrt_inv.unsqueeze(-1) * degree_sqrt_inv.unsqueeze(-2)

        return adj_norm


class GraphAttentionLayer(nn.Module):
    """图注意力层"""

    def __init__(self, in_features: int, out_features: int, num_heads: int = 8,
                 dropout: float = 0.0, alpha: float = 0.2):
        super().__init__()
        self.num_heads = num_heads
        self.out_features = out_features
        self.dropout = dropout
        self.alpha = alpha

        self.W = nn.Linear(in_features, out_features * num_heads, bias=False)
        self.a = nn.Linear(out_features * 2, 1, bias=False)
        self.leakyrelu = nn.LeakyReLU(alpha)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 节点特征 [batch_size, num_nodes, in_features]
            adj: 邻接矩阵 [batch_size, num_nodes, num_nodes]
        Returns:
            输出特征 [batch_size, num_nodes, out_features]
        """
        batch_size, num_nodes, _ = x.shape

        # 线性变换
        h = self.W(x)  # [batch, num_nodes, out_features * num_heads]
        h = h.view(batch_size, num_nodes, self.num_heads, self.out_features)

        # 计算注意力系数
        attention = self._compute_attention(h)  # [batch, num_heads, num_nodes, num_nodes]

        # 应用邻接矩阵mask
        attention = attention * adj.unsqueeze(1)  # 只关注连接的节点

        # 归一化注意力权重
        attention = F.softmax(attention, dim=-1)
        attention = F.dropout(attention, self.dropout, training=self.training)

        # 应用注意力
        h_prime = torch.matmul(attention, h)  # [batch, num_heads, num_nodes, out_features]

        # 多头拼接
        h_prime = h_prime.transpose(1, 2).contiguous()  # [batch, num_nodes, num_heads, out_features]
        h_prime = h_prime.view(batch_size, num_nodes, -1)  # [batch, num_nodes, num_heads * out_features]

        return h_prime

    def _compute_attention(self, h: torch.Tensor) -> torch.Tensor:
        """计算注意力系数"""
        batch_size, num_nodes, num_heads, out_features = h.shape

        # 为每个头准备特征
        h_i = h.unsqueeze(2).repeat(1, 1, num_nodes, 1, 1)  # [batch, num_nodes, num_nodes, num_heads, out_features]
        h_j = h.unsqueeze(1).repeat(1, num_nodes, 1, 1, 1)  # [batch, num_nodes, num_nodes, num_heads, out_features]

        # 拼接
        h_concat = torch.cat([h_i, h_j], dim=-1)  # [batch, num_nodes, num_nodes, num_heads, 2*out_features]

        # 计算注意力分数
        attention = self.a(h_concat).squeeze(-1)  # [batch, num_nodes, num_nodes, num_heads]
        attention = self.leakyrelu(attention)

        return attention.permute(0, 3, 1, 2)  # [batch, num_heads, num_nodes, num_nodes]


class ResidualBlock(nn.Module):
    """残差块"""

    def __init__(self, in_features: int, out_features: int, dropout: float = 0.0):
        super().__init__()
        self.linear1 = nn.Linear(in_features, out_features)
        self.linear2 = nn.Linear(out_features, out_features)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(out_features)
        self.norm2 = nn.LayerNorm(out_features)

        # 残差连接的投影
        self.residual_proj = nn.Linear(in_features, out_features) if in_features != out_features else nn.Identity()

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        residual = self.residual_proj(x)

        # 第一层
        x = self.linear1(x)
        x = self.norm1(x)
        x = F.relu(x)
        x = self.dropout(x)

        # 图卷积
        x = torch.bmm(adj, x)

        # 第二层
        x = self.linear2(x)
        x = self.norm2(x)

        # 残差连接
        x = x + residual
        x = F.relu(x)

        return x


class SpectralEncoder(nn.Module):
    """质谱频谱编码器"""

    def __init__(self, in_features: int = 3, hidden_features: int = 64,
                 num_layers: int = 4, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList()

        # 输入投影
        self.input_proj = nn.Linear(in_features, hidden_features)

        # 图卷积层
        for i in range(num_layers):
            self.layers.append(
                ResidualBlock(hidden_features, hidden_features, dropout=dropout)
            )

        self.norm = nn.LayerNorm(hidden_features)

    def forward(self, node_features: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        """
        Args:
            node_features: 节点特征 [batch_size, max_peaks, in_features]
            adjacency: 邻接矩阵 [batch_size, max_peaks, max_peaks]
        Returns:
            编码后的节点特征 [batch_size, max_peaks, hidden_features]
        """
        x = self.input_proj(node_features)

        for layer in self.layers:
            x = layer(x, adjacency)

        return self.norm(x)


class SpectrumDecoder(nn.Module):
    """质谱频谱解码器"""

    def __init__(self, in_features: int = 64, hidden_features: int = 32, out_features: int = 1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_features, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, out_features)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 编码特征 [batch_size, max_peaks, in_features]
        Returns:
            重建强度 [batch_size, max_peaks, 1]
        """
        return self.layers(x)
