#!/usr/bin/env python3
"""
质谱信号重建训练脚本
使用PINN+GNN进行质谱数据的去噪和重建
"""

import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning import seed_everything
import argparse
import yaml
from pathlib import Path
from typing import Dict, Any

# 导入自定义模块
from data.mgf_loader import create_data_loader
from models.lightning_module import SpectrumReconstructionModule
from utils.callbacks import get_training_callbacks


def load_config(config_path: str) -> Dict[str, Any]:
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def setup_data(config: Dict[str, Any]) -> Dict:
    """设置数据加载器"""
    data_config = config['data']

    # 如果没有指定训练文件，创建测试数据
    train_file = data_config.get('train_file')
    if not train_file or not Path(train_file).exists():
        print(f"Warning: Training file {train_file} not found. Creating test data...")
        test_content = """BEGIN IONS
TITLE=test_spectrum_1
RTINSECONDS=100.0
PEPMASS=500.0 1000.0
CHARGE=2+
SEQ=TESTPEPTIDE
100.0 100.0
200.0 200.0
300.0 300.0
400.0 400.0
500.0 500.0
END IONS
BEGIN IONS
TITLE=test_spectrum_2
RTINSECONDS=200.0
PEPMASS=600.0 1200.0
CHARGE=2+
SEQ=TESTPEPTIDE2
150.0 150.0
250.0 250.0
350.0 350.0
450.0 450.0
550.0 550.0
END IONS
"""

        test_file = Path("test_data.mgf")
        test_file.write_text(test_content)
        train_file = str(test_file)
        print(f"Created test data file: {train_file}")

    # 训练数据加载器
    train_loader = create_data_loader(
        mgf_file=train_file,
        batch_size=data_config['batch_size'],
        shuffle=True,
        num_workers=data_config.get('num_workers', 4),
        min_peaks=data_config.get('min_peaks', 10),
        max_peaks=data_config.get('max_peaks', 500),
        mz_range=tuple(data_config.get('mz_range', [50.0, 2000.0]))
    )

    # 验证数据加载器（如果有验证文件）
    val_loader = None
    if 'val_file' in data_config and data_config['val_file']:
        val_loader = create_data_loader(
            mgf_file=data_config['val_file'],
            batch_size=data_config['batch_size'],
            shuffle=False,
            num_workers=data_config.get('num_workers', 4),
            min_peaks=data_config.get('min_peaks', 10),
            max_peaks=data_config.get('max_peaks', 500),
            mz_range=tuple(data_config.get('mz_range', [50.0, 2000.0]))
        )

    return {
        'train_loader': train_loader,
        'val_loader': val_loader
    }


def setup_model(config: Dict[str, Any]) -> SpectrumReconstructionModule:
    """设置模型"""
    model_config = config['model']
    training_config = config['training']

    model = SpectrumReconstructionModule(model_config, training_config)
    return model


def setup_trainer(config: Dict[str, Any], logger: TensorBoardLogger) -> pl.Trainer:
    """设置训练器"""
    training_config = config['training']

    # 获取回调
    callbacks = get_training_callbacks(training_config)

    # 创建训练器
    trainer = pl.Trainer(
        max_epochs=training_config['max_epochs'],
        accelerator=training_config.get('accelerator', 'auto'),
        devices=training_config.get('devices', 'auto'),
        strategy=training_config.get('strategy', 'auto'),
        logger=logger,
        callbacks=callbacks,
        log_every_n_steps=training_config.get('log_every_n_steps', 10),
        enable_progress_bar=training_config.get('enable_progress_bar', True),
        enable_model_summary=training_config.get('enable_model_summary', True),
        gradient_clip_val=training_config.get('gradient_clip_val', 1.0),
        accumulate_grad_batches=training_config.get('accumulate_grad_batches', 1),
    )

    return trainer


def main():
    parser = argparse.ArgumentParser(description='质谱信号重建训练')
    parser.add_argument('--config', type=str, required=True,
                       help='配置文件路径')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子')
    parser.add_argument('--experiment_name', type=str, default='spectrum_reconstruction',
                       help='实验名称')

    args = parser.parse_args()

    # 设置随机种子
    seed_everything(args.seed)

    # 加载配置
    config = load_config(args.config)
    print(f"Loaded config from {args.config}")

    # 创建输出目录
    output_dir = Path(config.get('output_dir', 'outputs')) / args.experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # 设置日志
    logger = TensorBoardLogger(
        save_dir=output_dir / 'logs',
        name=args.experiment_name,
        version=None
    )

    # 设置数据
    print("Setting up data loaders...")
    data_loaders = setup_data(config)

    # 设置模型
    print("Setting up model...")
    model = setup_model(config)

    # 设置训练器
    print("Setting up trainer...")
    trainer = setup_trainer(config, logger)

    # 训练
    print("Starting training...")
    trainer.fit(
        model,
        train_dataloaders=data_loaders['train_loader'],
        val_dataloaders=data_loaders['val_loader']
    )

    # 测试（如果有测试数据）
    if 'test_file' in config['data'] and config['data']['test_file']:
        print("Running testing...")
        test_loader = create_data_loader(
            mgf_file=config['data']['test_file'],
            batch_size=config['data']['batch_size'],
            shuffle=False,
            num_workers=config['data'].get('num_workers', 4),
            min_peaks=config['data'].get('min_peaks', 10),
            max_peaks=config['data'].get('max_peaks', 500),
            mz_range=tuple(config['data'].get('mz_range', [50.0, 2000.0]))
        )

        trainer.test(model, dataloaders=test_loader)

    print(f"Training completed. Results saved to {output_dir}")


if __name__ == '__main__':
    main()
