import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from typing import Dict, Optional, Any
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from .spectrum_gnn import SpectrumReconstructionGNN


class SpectrumReconstructionModule(pl.LightningModule):
    """质谱重建Lightning模块"""

    def __init__(self, model_config: Dict[str, Any], training_config: Dict[str, Any]):
        super().__init__()
        self.save_hyperparameters()

        # 模型配置
        self.model_config = model_config
        self.training_config = training_config

        # 创建模型
        self.model = SpectrumReconstructionGNN(**model_config)

        # 损失权重
        self.reconstruction_weight = training_config.get('reconstruction_weight', 1.0)
        self.pinn_weight = training_config.get('pinn_weight', 0.1)

        # 训练指标
        self.train_metrics = []
        self.val_metrics = []

    def forward(self, batch: Dict) -> Dict[str, torch.Tensor]:
        return self.model(batch)

    def training_step(self, batch: Dict, batch_idx: int) -> torch.Tensor:
        outputs = self.model(batch)
        losses = self.model.get_total_loss(batch, outputs)

        # 记录损失
        self.log('train_loss', losses['total_loss'], prog_bar=True)
        self.log('train_reconstruction_loss', losses['reconstruction_loss'])
        self.log('train_pinn_loss', losses['pinn_peak_shape'] + losses['pinn_noise_model'] +
                losses['pinn_intensity_conservation'] + losses['pinn_isotope_pattern'])

        # 记录各个PINN约束
        for key, value in losses.items():
            if key.startswith('pinn_'):
                self.log(f'train_{key}', value)

        # 计算训练指标
        metrics = self._compute_metrics(outputs['reconstructed_intensity'], batch)
        for key, value in metrics.items():
            self.log(f'train_{key}', value)

        self.train_metrics.append(metrics)

        return losses['total_loss']

    def validation_step(self, batch: Dict, batch_idx: int) -> torch.Tensor:
        outputs = self.model(batch)
        losses = self.model.get_total_loss(batch, outputs)

        # 记录损失
        self.log('val_loss', losses['total_loss'], prog_bar=True)
        self.log('val_reconstruction_loss', losses['reconstruction_loss'])
        self.log('val_pinn_loss', losses['pinn_peak_shape'] + losses['pinn_noise_model'] +
                losses['pinn_intensity_conservation'] + losses['pinn_isotope_pattern'])

        # 计算验证指标
        metrics = self._compute_metrics(outputs['reconstructed_intensity'], batch)
        for key, value in metrics.items():
            self.log(f'val_{key}', value)

        self.val_metrics.append(metrics)

        return losses['total_loss']

    def test_step(self, batch: Dict, batch_idx: int) -> Dict[str, torch.Tensor]:
        outputs = self.model(batch)
        losses = self.model.get_total_loss(batch, outputs)

        # 计算测试指标
        metrics = self._compute_metrics(outputs['reconstructed_intensity'], batch)

        # 合并结果
        results = {
            'test_loss': losses['total_loss'],
            'test_reconstruction_loss': losses['reconstruction_loss'],
            **metrics
        }

        # 记录结果
        for key, value in results.items():
            self.log(key, value)

        return results

    def _compute_metrics(self, reconstructed: torch.Tensor, batch: Dict) -> Dict[str, float]:
        """计算评估指标"""
        target = batch['intensity']  # [batch, max_peaks]
        mask = batch['mask']         # [batch, max_peaks]

        # 只计算有效峰的指标
        metrics = {}

        for b in range(reconstructed.shape[0]):
            valid_mask = mask[b]
            if not valid_mask.any():
                continue

            pred_b = reconstructed[b, valid_mask, 0].detach().cpu().numpy()
            true_b = target[b, valid_mask].cpu().numpy()

            if len(pred_b) == 0 or len(true_b) == 0:
                continue

            # MSE
            mse = mean_squared_error(true_b, pred_b)
            # MAE
            mae = mean_absolute_error(true_b, pred_b)
            # RMSE
            rmse = np.sqrt(mse)
            # R²
            r2 = r2_score(true_b, pred_b) if np.var(true_b) > 0 else 0.0

            # 相对误差
            relative_error = np.mean(np.abs(pred_b - true_b) / (np.abs(true_b) + 1e-8))

            metrics_b = {
                'mse': mse,
                'mae': mae,
                'rmse': rmse,
                'r2': r2,
                'relative_error': relative_error
            }

            # 累积到批次指标
            if not metrics:
                metrics = metrics_b
            else:
                for key in metrics_b:
                    metrics[key] += metrics_b[key]

        # 平均化
        if metrics:
            num_samples = reconstructed.shape[0]
            for key in metrics:
                metrics[key] /= num_samples

        return metrics

    def configure_optimizers(self):
        """配置优化器和学习率调度器"""
        # 优化器
        optimizer = AdamW(
            self.parameters(),
            lr=float(self.training_config.get('learning_rate', 1e-3)),
            weight_decay=float(self.training_config.get('weight_decay', 1e-4)),
            betas=tuple(self.training_config.get('betas', (0.9, 0.999)))
        )

        # 学习率调度器
        scheduler_config = self.training_config.get('scheduler', {})
        scheduler_type = scheduler_config.get('type', 'cosine')

        if scheduler_type == 'cosine':
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=int(scheduler_config.get('T_max', 100)),
                eta_min=float(scheduler_config.get('eta_min', 1e-6))
            )
        elif scheduler_type == 'step':
            scheduler = StepLR(
                optimizer,
                step_size=int(scheduler_config.get('step_size', 30)),
                gamma=float(scheduler_config.get('gamma', 0.1))
            )
        else:
            return optimizer

        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val_loss',
                'interval': 'epoch',
                'frequency': 1
            }
        }

    def on_train_epoch_end(self):
        """训练epoch结束回调"""
        # 计算平均训练指标
        if self.train_metrics:
            avg_metrics = {}
            for key in self.train_metrics[0].keys():
                values = [m.get(key, 0) for m in self.train_metrics]
                avg_metrics[f'train_avg_{key}'] = np.mean(values)

            for key, value in avg_metrics.items():
                self.log(key, value)

            self.train_metrics.clear()

    def on_validation_epoch_end(self):
        """验证epoch结束回调"""
        # 计算平均验证指标
        if self.val_metrics:
            avg_metrics = {}
            for key in self.train_metrics[0].keys():
                values = [m.get(key, 0) for m in self.val_metrics]
                avg_metrics[f'val_avg_{key}'] = np.mean(values)

            for key, value in avg_metrics.items():
                self.log(key, value)

            self.val_metrics.clear()

    def predict_step(self, batch: Dict, batch_idx: int) -> Dict[str, torch.Tensor]:
        """预测步骤"""
        outputs = self.model(batch)

        return {
            'reconstructed_intensity': outputs['reconstructed_intensity'],
            'original_intensity': batch['intensity'],
            'mz': batch['mz'],
            'mask': batch['mask'],
            'titles': batch.get('title', [])
        }
