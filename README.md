# PIMSGNN: Physics-Informed Mass Spectrometry Graph Neural Network

质谱信号重建与去噪的PINN+GNN方法

## 概述

本项目实现了一个基于物理信息神经网络（PINN）和图神经网络（GNN）的质谱信号重建与去噪系统。该方法将质谱数据建模为图结构，使用GNN学习峰间关系，同时通过PINN约束确保重建结果符合物理规律。

## 主要特性

### GNN建模
- 将每个质谱峰作为图节点
- 基于m/z距离构建节点间边
- 多层图卷积学习峰间复杂关系

### PINN约束
- **峰形状约束**：确保重建峰符合物理分布
- **噪声模型约束**：建模高斯和泊松噪声特性
- **强度守恒约束**：保持总离子强度守恒
- **同位素模式约束**：约束C13/C12等同位素峰比例

## 项目结构

```
PIMSGNN/
├── data/                    # 数据处理模块
│   └── mgf_loader.py       # MGF文件解析器
├── models/                 # 模型定义
│   ├── gnn_layers.py      # GNN层实现
│   ├── pinn_constraints.py # PINN约束
│   ├── spectrum_gnn.py    # 主模型
│   └── lightning_module.py # Lightning包装
├── utils/                  # 工具函数
│   └── callbacks.py       # 训练回调
├── configs/               # 配置文件
│   └── default.yaml       # 默认配置
├── train.py              # 训练脚本
├── requirements.txt      # 依赖包
└── README.md            # 文档
```

## 安装

```bash
# 克隆项目
git clone <repository-url>
cd PIMSGNN

# 安装依赖
pip install -r requirements.txt
```

## 数据格式

支持MGF格式的质谱数据：

```
BEGIN IONS
TITLE=...
RTINSECONDS=...
PEPMASS=... ...
CHARGE=...
SEQ=...
110.0622711 621.3756103516
110.0712891 21246.578125
...
END IONS
```

## 使用方法

### 1. 配置训练参数

编辑 `configs/default.yaml` 文件，设置数据路径和其他参数：

```yaml
data:
  train_file: /path/to/train_dataset.mgf
  batch_size: 16
  # ... 其他参数

model:
  hidden_features: 64
  num_layers: 4
  # ... 模型参数

training:
  max_epochs: 100
  learning_rate: 1e-3
  # ... 训练参数
```

### 2. 运行训练

```bash
python train.py --config configs/default.yaml --experiment_name my_experiment
```

### 3. 监控训练

训练日志保存在 `outputs/my_experiment/logs/` 目录中，可以使用TensorBoard查看：

```bash
tensorboard --logdir outputs/my_experiment/logs
```

## 模型架构

### 图构建
- **节点特征**：`[m/z, 归一化强度, 相对位置]`
- **边权重**：基于m/z距离的相似性 `exp(-Δm/z / 10.0)`

### GNN编码器
- 多层残差图卷积网络
- 层归一化和dropout正则化

### PINN解码器
- 基于物理约束的重建头
- 多项式重建损失 + 物理约束损失

## 评估指标

- **MSE/MAE/RMSE**：重建误差
- **R²**：决定系数
- **相对误差**：归一化误差
- **物理一致性**：约束违反度量

## 应用场景

1. **低信噪比谱图重建**
2. **质谱数据压缩与传输**
3. **谱图标准化**
4. **未知化合物谱图预测**
5. **多级质谱碎片模式学习**

## 引用

如果您在研究中使用了本代码，请考虑引用：

```bibtex
@article{pims-gnn,
  title={Physics-Informed Graph Neural Networks for Mass Spectrometry Signal Reconstruction},
  author={Your Name},
  journal={Journal},
  year={2024}
}
```

## 许可证

本项目采用MIT许可证。
