import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback, ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional
import seaborn as sns


class SpectrumVisualizationCallback(Callback):
    """质谱可视化回调"""

    def __init__(self, log_every_n_epochs: int = 10, num_samples: int = 3):
        self.log_every_n_epochs = log_every_n_epochs
        self.num_samples = num_samples

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """验证epoch结束时生成可视化"""
        if trainer.current_epoch % self.log_every_n_epochs != 0:
            return

        # 获取验证数据的一个批次
        val_dataloader = trainer.val_dataloaders[0] if trainer.val_dataloaders else None
        if val_dataloader is None:
            return

        # 设置为评估模式
        pl_module.eval()
        with torch.no_grad():
            # 获取一个批次的数据
            batch = next(iter(val_dataloader))

            # 移动到设备
            batch = {k: v.to(pl_module.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}

            # 预测
            outputs = pl_module(batch)
            reconstructed = outputs['reconstructed_intensity']

            # 可视化前几个样本
            for i in range(min(self.num_samples, batch['batch_size'])):
                self._plot_spectrum_comparison(
                    batch, reconstructed, i, trainer.current_epoch, trainer.logger
                )

        pl_module.train()

    def _plot_spectrum_comparison(self, batch: Dict, reconstructed: torch.Tensor,
                                sample_idx: int, epoch: int, logger):
        """绘制谱图对比"""
        mz = batch['mz'][sample_idx].cpu().numpy()
        original_intensity = batch['intensity'][sample_idx].cpu().numpy()
        reconstructed_intensity = reconstructed[sample_idx, :, 0].cpu().numpy()
        mask = batch['mask'][sample_idx].cpu().numpy()
        title = batch.get('title', [f'Sample_{sample_idx}'])[sample_idx]

        # 只绘制有效峰
        valid_indices = np.where(mask)[0]
        mz_valid = mz[valid_indices]
        orig_valid = original_intensity[valid_indices]
        recon_valid = reconstructed_intensity[valid_indices]

        # 创建图表
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

        # 原始谱图
        ax1.bar(mz_valid, orig_valid, width=0.1, alpha=0.7, color='blue', label='Original')
        ax1.set_title(f'Original Spectrum - {title}')
        ax1.set_xlabel('m/z')
        ax1.set_ylabel('Intensity')
        ax1.legend()

        # 重建谱图对比
        ax2.bar(mz_valid, orig_valid, width=0.05, alpha=0.5, color='blue', label='Original')
        ax2.bar(mz_valid, recon_valid, width=0.05, alpha=0.5, color='red', label='Reconstructed')
        ax2.set_title(f'Spectrum Comparison - Epoch {epoch}')
        ax2.set_xlabel('m/z')
        ax2.set_ylabel('Intensity')
        ax2.legend()

        plt.tight_layout()

        # 记录到tensorboard
        if isinstance(logger, TensorBoardLogger):
            logger.experiment.add_figure(
                f'spectrum_comparison/sample_{sample_idx}',
                fig, epoch
            )

        plt.close(fig)


class MetricsTrackingCallback(Callback):
    """指标跟踪回调"""

    def __init__(self):
        self.train_losses = []
        self.val_losses = []
        self.train_metrics = []
        self.val_metrics = []

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """训练epoch结束"""
        metrics = trainer.callback_metrics
        epoch_metrics = {
            'epoch': trainer.current_epoch,
            'train_loss': metrics.get('train_loss', 0),
            'train_reconstruction_loss': metrics.get('train_reconstruction_loss', 0),
            'train_mse': metrics.get('train_mse', 0),
            'train_mae': metrics.get('train_mae', 0),
            'train_r2': metrics.get('train_r2', 0)
        }
        self.train_metrics.append(epoch_metrics)

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """验证epoch结束"""
        metrics = trainer.callback_metrics
        epoch_metrics = {
            'epoch': trainer.current_epoch,
            'val_loss': metrics.get('val_loss', 0),
            'val_reconstruction_loss': metrics.get('val_reconstruction_loss', 0),
            'val_mse': metrics.get('val_mse', 0),
            'val_mae': metrics.get('val_mae', 0),
            'val_r2': metrics.get('val_r2', 0)
        }
        self.val_metrics.append(epoch_metrics)

        # 打印摘要
        print(f"\nEpoch {trainer.current_epoch}: "
              ".4f"
              ".4f"
              ".4f")

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """训练结束时保存指标历史"""
        history = {
            'train_metrics': self.train_metrics,
            'val_metrics': self.val_metrics
        }

        # 保存到文件
        save_path = Path(trainer.default_root_dir) / 'metrics_history.npy'
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(save_path, history)

        print(f"\nMetrics history saved to {save_path}")


class PINNLossWeightScheduler(Callback):
    """PINN损失权重调度器"""

    def __init__(self, initial_weight: float = 0.1, final_weight: float = 1.0,
                 warmup_epochs: int = 10, total_epochs: int = 100):
        self.initial_weight = initial_weight
        self.final_weight = final_weight
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        """训练epoch开始时调整PINN权重"""
        current_epoch = trainer.current_epoch

        if current_epoch < self.warmup_epochs:
            # 预热阶段：逐渐增加权重
            weight = self.initial_weight + (self.final_weight - self.initial_weight) * \
                    (current_epoch / self.warmup_epochs)
        else:
            # 主要训练阶段：保持较高权重
            weight = self.final_weight

        # 更新模型中的权重
        if hasattr(pl_module, 'pinn_weight'):
            pl_module.pinn_weight = weight

        # 记录权重
        pl_module.log('pinn_weight', weight)


def get_training_callbacks(config: Dict) -> List[Callback]:
    """获取训练回调列表"""
    callbacks = []

    # 模型检查点
    checkpoint_callback = ModelCheckpoint(
        dirpath=config.get('checkpoint_dir', 'checkpoints'),
        filename='{epoch:02d}-{val_loss:.4f}',
        monitor='val_loss',
        mode='min',
        save_top_k=config.get('save_top_k', 3),
        save_last=True,
        every_n_epochs=config.get('checkpoint_every_n_epochs', 1)
    )
    callbacks.append(checkpoint_callback)

    # 早停
    if config.get('early_stopping', True):
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=config.get('patience', 20),
            mode='min',
            min_delta=config.get('min_delta', 1e-4)
        )
        callbacks.append(early_stopping)

    # 学习率监控
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    callbacks.append(lr_monitor)

    # 质谱可视化
    if config.get('spectrum_visualization', True):
        spectrum_viz = SpectrumVisualizationCallback(
            log_every_n_epochs=config.get('viz_every_n_epochs', 10),
            num_samples=config.get('viz_num_samples', 3)
        )
        callbacks.append(spectrum_viz)

    # 指标跟踪
    metrics_tracking = MetricsTrackingCallback()
    callbacks.append(metrics_tracking)

    # PINN权重调度
    if config.get('pinn_weight_scheduling', True):
        pinn_scheduler = PINNLossWeightScheduler(
            initial_weight=config.get('initial_pinn_weight', 0.1),
            final_weight=config.get('final_pinn_weight', 1.0),
            warmup_epochs=config.get('pinn_warmup_epochs', 10),
            total_epochs=config.get('max_epochs', 100)
        )
        callbacks.append(pinn_scheduler)

    return callbacks
