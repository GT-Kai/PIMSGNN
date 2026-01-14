import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
import numpy as np


class PeakShapeConstraint(nn.Module):
    """峰形状物理约束"""

    def __init__(self, mz_resolution: float = 0.01):
        super().__init__()
        self.mz_resolution = mz_resolution

    def forward(self, reconstructed_intensity: torch.Tensor, mz: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """
        约束峰形状符合物理规律（高斯分布或洛伦兹分布）
        Args:
            reconstructed_intensity: 重建强度 [batch, max_peaks, 1]
            mz: m/z值 [batch, max_peaks]
            mask: 有效峰mask [batch, max_peaks]
        Returns:
            形状约束损失
        """
        batch_size, max_peaks, _ = reconstructed_intensity.shape

        loss = 0.0
        valid_count = 0

        for b in range(batch_size):
            valid_peaks = mask[b]
            if not valid_peaks.any():
                continue

            intensity_b = reconstructed_intensity[b, valid_peaks, 0]  # [num_valid_peaks]
            mz_b = mz[b, valid_peaks]  # [num_valid_peaks]

            # 计算峰宽约束（基于m/z值）
            # 峰宽通常与sqrt(m/z)成正比
            expected_width = torch.sqrt(mz_b) * self.mz_resolution

            # 计算相邻峰的距离
            if len(mz_b) > 1:
                mz_sorted, sort_idx = torch.sort(mz_b)
                intensity_sorted = intensity_b[sort_idx]

                peak_distances = mz_sorted[1:] - mz_sorted[:-1]
                min_distance = torch.min(peak_distances)

                # 峰宽应该小于峰间距的1/3
                width_constraint = torch.mean(F.relu(expected_width - min_distance / 3.0))
                loss += width_constraint

            valid_count += 1

        return loss / max(valid_count, 1)


class NoiseModelConstraint(nn.Module):
    """噪声模型约束"""

    def __init__(self, noise_level: float = 0.01, poisson_noise: bool = True):
        super().__init__()
        self.noise_level = noise_level
        self.poisson_noise = poisson_noise

    def forward(self, reconstructed_intensity: torch.Tensor, original_intensity: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """
        约束重建信号的噪声特性
        Args:
            reconstructed_intensity: 重建强度 [batch, max_peaks, 1]
            original_intensity: 原始强度 [batch, max_peaks]
            mask: 有效峰mask [batch, max_peaks]
        Returns:
            噪声约束损失
        """
        batch_size, max_peaks, _ = reconstructed_intensity.shape

        loss = 0.0
        valid_count = 0

        for b in range(batch_size):
            valid_peaks = mask[b]
            if not valid_peaks.any():
                continue

            recon_b = reconstructed_intensity[b, valid_peaks, 0]
            orig_b = original_intensity[b, valid_peaks]

            # 高斯噪声约束
            noise_residual = recon_b - orig_b
            gaussian_noise_loss = torch.mean(noise_residual ** 2) / (self.noise_level ** 2)

            # 泊松噪声约束（适用于计数型数据）
            if self.poisson_noise and torch.all(orig_b >= 0):
                # 对于泊松分布，Var(X) = E(X)，所以噪声标准差与信号强度成正比
                expected_noise = torch.sqrt(torch.clamp(orig_b, min=1.0))
                poisson_loss = torch.mean((noise_residual / (expected_noise + 1e-8)) ** 2)
                loss += 0.5 * (gaussian_noise_loss + poisson_loss)
            else:
                loss += gaussian_noise_loss

            valid_count += 1

        return loss / max(valid_count, 1)


class IntensityConservationConstraint(nn.Module):
    """强度守恒约束"""

    def __init__(self, conservation_tolerance: float = 0.1):
        super().__init__()
        self.conservation_tolerance = conservation_tolerance

    def forward(self, reconstructed_intensity: torch.Tensor, original_intensity: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """
        约束总强度守恒
        Args:
            reconstructed_intensity: 重建强度 [batch, max_peaks, 1]
            original_intensity: 原始强度 [batch, max_peaks]
            mask: 有效峰mask [batch, max_peaks]
        Returns:
            强度守恒损失
        """
        batch_size, max_peaks, _ = reconstructed_intensity.shape

        loss = 0.0
        valid_count = 0

        for b in range(batch_size):
            valid_peaks = mask[b]
            if not valid_peaks.any():
                continue

            recon_b = reconstructed_intensity[b, valid_peaks, 0]
            orig_b = original_intensity[b, valid_peaks]

            # 总强度守恒
            total_recon = torch.sum(recon_b)
            total_orig = torch.sum(orig_b)

            if total_orig > 0:
                conservation_ratio = total_recon / total_orig
                conservation_loss = F.mse_loss(conservation_ratio, torch.tensor(1.0, device=recon_b.device))
                loss += conservation_loss

                # 强度分布约束（KL散度）
                # 将强度归一化为概率分布
                recon_prob = F.softmax(recon_b, dim=0)
                orig_prob = F.softmax(orig_b, dim=0)
                kl_loss = F.kl_div(torch.log(recon_prob + 1e-8), orig_prob, reduction='sum')
                loss += 0.1 * kl_loss

            valid_count += 1

        return loss / max(valid_count, 1)


class IsotopePatternConstraint(nn.Module):
    """同位素峰模式约束"""

    def __init__(self, isotope_patterns: Optional[Dict] = None):
        super().__init__()
        # 默认碳同位素模式（C13/C12 ≈ 1.1%）
        self.isotope_patterns = isotope_patterns or {
            'C13_C12_ratio': 0.011,
            'mz_offset': 1.00335  # C13 - C12的质量差
        }

    def forward(self, reconstructed_intensity: torch.Tensor, mz: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """
        约束同位素峰的强度关系
        Args:
            reconstructed_intensity: 重建强度 [batch, max_peaks, 1]
            mz: m/z值 [batch, max_peaks]
            mask: 有效峰mask [batch, max_peaks]
        Returns:
            同位素约束损失
        """
        batch_size, max_peaks, _ = reconstructed_intensity.shape

        loss = 0.0
        valid_count = 0

        for b in range(batch_size):
            valid_peaks = mask[b]
            if not valid_peaks.any():
                continue

            intensity_b = reconstructed_intensity[b, valid_peaks, 0]
            mz_b = mz[b, valid_peaks]

            # 寻找可能的同位素对
            isotope_loss = self._find_isotope_pairs(mz_b, intensity_b)
            loss += isotope_loss

            valid_count += 1

        return loss / max(valid_count, 1)

    def _find_isotope_pairs(self, mz: torch.Tensor, intensity: torch.Tensor) -> torch.Tensor:
        """寻找并约束同位素峰对"""
        if len(mz) < 2:
            return torch.tensor(0.0, device=mz.device)

        loss = 0.0
        pair_count = 0

        # 对每个峰寻找可能的同位素峰
        for i in range(len(mz)):
            mz_i = mz[i]
            intensity_i = intensity[i]

            # 计算期望的同位素峰位置
            expected_mz = mz_i + self.isotope_patterns['mz_offset']

            # 寻找最接近的峰
            mz_diff = torch.abs(mz - expected_mz)
            min_idx = torch.argmin(mz_diff)
            min_diff = mz_diff[min_idx]

            # 如果距离足够近（< 0.01 Da），认为是同位素峰
            if min_diff < 0.01 and min_idx != i:
                intensity_j = intensity[min_idx]

                # 约束强度比
                expected_ratio = self.isotope_patterns['C13_C12_ratio']
                actual_ratio = intensity_j / (intensity_i + 1e-8)

                ratio_loss = F.mse_loss(actual_ratio, torch.tensor(expected_ratio, device=mz.device))
                loss += ratio_loss
                pair_count += 1

        return loss / max(pair_count, 1)


class PINNConstraints(nn.Module):
    """PINN约束集合"""

    def __init__(self, constraint_weights: Optional[Dict[str, float]] = None):
        super().__init__()
        self.constraint_weights = constraint_weights or {
            'peak_shape': 1.0,
            'noise_model': 1.0,
            'intensity_conservation': 1.0,
            'isotope_pattern': 0.5
        }

        self.peak_shape = PeakShapeConstraint()
        self.noise_model = NoiseModelConstraint()
        self.intensity_conservation = IntensityConservationConstraint()
        self.isotope_pattern = IsotopePatternConstraint()

    def forward(self, reconstructed_intensity: torch.Tensor, original_data: Dict) -> Dict[str, torch.Tensor]:
        """
        计算所有PINN约束
        Args:
            reconstructed_intensity: 重建强度 [batch, max_peaks, 1]
            original_data: 原始数据字典
        Returns:
            各约束的损失字典
        """
        losses = {}

        # 峰形状约束
        losses['peak_shape'] = self.constraint_weights['peak_shape'] * \
            self.peak_shape(reconstructed_intensity, original_data['mz'], original_data['mask'])

        # 噪声模型约束
        losses['noise_model'] = self.constraint_weights['noise_model'] * \
            self.noise_model(reconstructed_intensity, original_data['intensity'], original_data['mask'])

        # 强度守恒约束
        losses['intensity_conservation'] = self.constraint_weights['intensity_conservation'] * \
            self.intensity_conservation(reconstructed_intensity, original_data['intensity'], original_data['mask'])

        # 同位素模式约束
        losses['isotope_pattern'] = self.constraint_weights['isotope_pattern'] * \
            self.isotope_pattern(reconstructed_intensity, original_data['mz'], original_data['mask'])

        # 总损失
        losses['total_pinn'] = sum(losses.values())

        return losses
