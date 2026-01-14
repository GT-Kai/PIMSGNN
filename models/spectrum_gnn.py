import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
from .gnn_layers import SpectralEncoder, SpectrumDecoder
from .pinn_constraints import PINNConstraints


class SpectrumReconstructionGNN(nn.Module):
    """质谱信号重建GNN模型"""

    def __init__(self, in_features: int = 3, hidden_features: int = 64,
                 num_layers: int = 4, dropout: float = 0.1,
                 pinn_constraint_weights: Optional[Dict[str, float]] = None):
        super().__init__()

        # GNN组件
        self.encoder = SpectralEncoder(in_features, hidden_features, num_layers, dropout)
        self.decoder = SpectrumDecoder(hidden_features, hidden_features // 2)

        # PINN约束
        self.pinn_constraints = PINNConstraints(pinn_constraint_weights)

        # 输出层
        self.final_layer = nn.Sequential(
            nn.Linear(hidden_features + 3, hidden_features),  # 包含原始特征
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_features, 1)
        )

    def forward(self, batch_data: Dict) -> Dict[str, torch.Tensor]:
        """
        前向传播
        Args:
            batch_data: 批次数据字典
        Returns:
            输出字典
        """
        node_features = batch_data['node_features']  # [batch, max_peaks, 3]
        adjacency = batch_data['adjacency']        # [batch, max_peaks, max_peaks]
        mask = batch_data['mask']                   # [batch, max_peaks]

        # 编码
        encoded_features = self.encoder(node_features, adjacency)  # [batch, max_peaks, hidden]

        # 解码
        decoded_intensity = self.decoder(encoded_features)  # [batch, max_peaks, 1]

        # 融合原始特征
        combined_features = torch.cat([encoded_features, node_features], dim=-1)  # [batch, max_peaks, hidden+3]
        final_intensity = self.final_layer(combined_features)  # [batch, max_peaks, 1]

        # 应用mask
        final_intensity = final_intensity * mask.unsqueeze(-1)

        # 计算PINN约束
        pinn_losses = self.pinn_constraints(final_intensity, batch_data)

        return {
            'reconstructed_intensity': final_intensity,
            'encoded_features': encoded_features,
            'pinn_losses': pinn_losses
        }

    def get_reconstruction_loss(self, reconstructed: torch.Tensor, target: torch.Tensor,
                               mask: torch.Tensor) -> torch.Tensor:
        """
        计算重建损失
        Args:
            reconstructed: 重建强度 [batch, max_peaks, 1]
            target: 目标强度 [batch, max_peaks]
            mask: 有效峰mask [batch, max_peaks]
        Returns:
            重建损失
        """
        # 只计算有效峰的损失
        valid_recon = reconstructed[mask.unsqueeze(-1)]  # [num_valid, 1]
        valid_target = target[mask]                       # [num_valid]

        if len(valid_recon) == 0:
            return torch.tensor(0.0, device=reconstructed.device)

        # MSE损失
        mse_loss = F.mse_loss(valid_recon.squeeze(-1), valid_target)

        # Huber损失（对异常值更鲁棒）
        huber_loss = F.smooth_l1_loss(valid_recon.squeeze(-1), valid_target)

        return 0.8 * mse_loss + 0.2 * huber_loss

    def get_total_loss(self, batch_data: Dict, outputs: Dict) -> Dict[str, torch.Tensor]:
        """
        计算总损失
        Args:
            batch_data: 批次数据
            outputs: 模型输出
        Returns:
            损失字典
        """
        reconstructed = outputs['reconstructed_intensity']
        target_intensity = batch_data['intensity']
        mask = batch_data['mask']

        # 重建损失
        reconstruction_loss = self.get_reconstruction_loss(reconstructed, target_intensity, mask)

        # PINN约束损失
        pinn_losses = outputs['pinn_losses']

        # 总损失
        total_loss = reconstruction_loss + pinn_losses['total_pinn']

        return {
            'total_loss': total_loss,
            'reconstruction_loss': reconstruction_loss,
            'pinn_peak_shape': pinn_losses['peak_shape'],
            'pinn_noise_model': pinn_losses['noise_model'],
            'pinn_intensity_conservation': pinn_losses['intensity_conservation'],
            'pinn_isotope_pattern': pinn_losses['isotope_pattern']
        }
