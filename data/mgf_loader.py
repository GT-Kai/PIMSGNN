import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Tuple, Optional
import re
from pathlib import Path


class Spectrum:
    """单个质谱数据类"""

    def __init__(self, title: str = "", rt: float = 0.0, pepmass: Tuple[float, float] = (0.0, 0.0),
                 charge: int = 0, sequence: str = "", mz: np.ndarray = None, intensity: np.ndarray = None):
        self.title = title
        self.retention_time = rt
        self.pepmass = pepmass  # (mz, intensity)
        self.charge = charge
        self.sequence = sequence
        self.mz = mz if mz is not None else np.array([])
        self.intensity = intensity if intensity is not None else np.array([])

    def __len__(self):
        return len(self.mz)

    def to_dict(self) -> Dict:
        return {
            'title': self.title,
            'retention_time': self.retention_time,
            'pepmass': self.pepmass,
            'charge': self.charge,
            'sequence': self.sequence,
            'mz': self.mz,
            'intensity': self.intensity
        }


class MGFDataset(Dataset):
    """MGF格式质谱数据集"""

    def __init__(self, mgf_file: str, min_peaks: int = 10, max_peaks: int = 500,
                 mz_range: Tuple[float, float] = (50.0, 2000.0)):
        """
        Args:
            mgf_file: MGF文件路径
            min_peaks: 最少峰数
            max_peaks: 最多峰数（用于截断）
            mz_range: m/z范围
        """
        self.mgf_file = mgf_file
        self.min_peaks = min_peaks
        self.max_peaks = max_peaks
        self.mz_range = mz_range
        self.spectra = self._parse_mgf()

    def _parse_mgf(self) -> List[Spectrum]:
        """解析MGF文件"""
        spectra = []
        current_spectrum = None

        with open(self.mgf_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                if line == 'BEGIN IONS':
                    current_spectrum = Spectrum()
                elif line == 'END IONS':
                    if current_spectrum and len(current_spectrum) >= self.min_peaks:
                        # 过滤m/z范围并排序
                        mask = (current_spectrum.mz >= self.mz_range[0]) & (current_spectrum.mz <= self.mz_range[1])
                        current_spectrum.mz = current_spectrum.mz[mask]
                        current_spectrum.intensity = current_spectrum.intensity[mask]

                        # 按m/z排序
                        sort_idx = np.argsort(current_spectrum.mz)
                        current_spectrum.mz = current_spectrum.mz[sort_idx]
                        current_spectrum.intensity = current_spectrum.intensity[sort_idx]

                        # 限制峰数
                        if len(current_spectrum) > self.max_peaks:
                            # 选择强度最高的峰
                            top_indices = np.argsort(current_spectrum.intensity)[-self.max_peaks:]
                            current_spectrum.mz = current_spectrum.mz[top_indices]
                            current_spectrum.intensity = current_spectrum.intensity[top_indices]

                            # 重新排序
                            sort_idx = np.argsort(current_spectrum.mz)
                            current_spectrum.mz = current_spectrum.mz[sort_idx]
                            current_spectrum.intensity = current_spectrum.intensity[sort_idx]

                        spectra.append(current_spectrum)
                    current_spectrum = None
                elif current_spectrum is not None:
                    if line.startswith('TITLE='):
                        current_spectrum.title = line[6:]
                    elif line.startswith('RTINSECONDS='):
                        current_spectrum.retention_time = float(line[12:])
                    elif line.startswith('PEPMASS='):
                        parts = line[8:].split()
                        current_spectrum.pepmass = (float(parts[0]), float(parts[1]) if len(parts) > 1 else 0.0)
                    elif line.startswith('CHARGE='):
                        charge_str = line[7:]
                        # 解析电荷，如"2+" -> 2
                        match = re.match(r'(\d+)\+', charge_str)
                        if match:
                            current_spectrum.charge = int(match.group(1))
                    elif line.startswith('SEQ='):
                        current_spectrum.sequence = line[4:]
                    else:
                        # 解析m/z 和强度
                        try:
                            parts = line.split()
                            if len(parts) >= 2:
                                mz_val = float(parts[0])
                                intensity_val = float(parts[1])

                                if current_spectrum.mz is None:
                                    current_spectrum.mz = np.array([mz_val])
                                    current_spectrum.intensity = np.array([intensity_val])
                                else:
                                    current_spectrum.mz = np.append(current_spectrum.mz, mz_val)
                                    current_spectrum.intensity = np.append(current_spectrum.intensity, intensity_val)
                        except (ValueError, IndexError):
                            continue

        print(f"Loaded {len(spectra)} spectra from {self.mgf_file}")
        return spectra

    def __len__(self):
        return len(self.spectra)

    def __getitem__(self, idx) -> Dict:
        spectrum = self.spectra[idx]

        # 归一化强度
        intensity_norm = spectrum.intensity / np.max(spectrum.intensity) if np.max(spectrum.intensity) > 0 else spectrum.intensity

        # 创建图结构数据
        # 将每个峰作为节点，计算峰间距离作为边权重
        num_peaks = len(spectrum.mz)
        if num_peaks > 0:
            # 计算峰间距离矩阵
            mz_diff = np.abs(spectrum.mz[:, None] - spectrum.mz[None, :])
            # 构建邻接矩阵（基于m/z距离的相似性）
            adjacency = np.exp(-mz_diff / 10.0)  # 距离衰减
            np.fill_diagonal(adjacency, 0)  # 对角线置0

            # 节点特征：[m/z, 归一化强度, 相对位置]
            relative_pos = (spectrum.mz - np.min(spectrum.mz)) / (np.max(spectrum.mz) - np.min(spectrum.mz) + 1e-8)
            node_features = np.column_stack([spectrum.mz, intensity_norm, relative_pos])

            return {
                'mz': torch.tensor(spectrum.mz, dtype=torch.float32),
                'intensity': torch.tensor(spectrum.intensity, dtype=torch.float32),
                'intensity_norm': torch.tensor(intensity_norm, dtype=torch.float32),
                'node_features': torch.tensor(node_features, dtype=torch.float32),
                'adjacency': torch.tensor(adjacency, dtype=torch.float32),
                'num_peaks': num_peaks,
                'pepmass': torch.tensor(spectrum.pepmass, dtype=torch.float32),
                'charge': spectrum.charge,
                'title': spectrum.title
            }
        else:
            # 空谱图的默认值
            return {
                'mz': torch.tensor([], dtype=torch.float32),
                'intensity': torch.tensor([], dtype=torch.float32),
                'intensity_norm': torch.tensor([], dtype=torch.float32),
                'node_features': torch.tensor([], dtype=torch.float32),
                'adjacency': torch.tensor([], dtype=torch.float32),
                'num_peaks': 0,
                'pepmass': torch.tensor([0.0, 0.0], dtype=torch.float32),
                'charge': 0,
                'title': spectrum.title
            }


def collate_fn(batch: List[Dict]) -> Dict:
    """批处理函数"""
    # 过滤掉空谱图
    batch = [item for item in batch if item['num_peaks'] > 0]

    if not batch:
        return {}

    # 找到最大峰数
    max_peaks = max(item['num_peaks'] for item in batch)

    # 填充到相同大小
    padded_mz = []
    padded_intensity = []
    padded_intensity_norm = []
    padded_node_features = []
    padded_adjacency = []
    masks = []

    for item in batch:
        num_peaks = item['num_peaks']

        # 填充m/z和强度
        mz_pad = torch.zeros(max_peaks)
        intensity_pad = torch.zeros(max_peaks)
        intensity_norm_pad = torch.zeros(max_peaks)
        node_features_pad = torch.zeros(max_peaks, 3)
        adjacency_pad = torch.zeros(max_peaks, max_peaks)
        mask = torch.zeros(max_peaks, dtype=torch.bool)

        if num_peaks > 0:
            mz_pad[:num_peaks] = item['mz']
            intensity_pad[:num_peaks] = item['intensity']
            intensity_norm_pad[:num_peaks] = item['intensity_norm']
            node_features_pad[:num_peaks] = item['node_features']
            adjacency_pad[:num_peaks, :num_peaks] = item['adjacency']
            mask[:num_peaks] = True

        padded_mz.append(mz_pad)
        padded_intensity.append(intensity_pad)
        padded_intensity_norm.append(intensity_norm_pad)
        padded_node_features.append(node_features_pad)
        padded_adjacency.append(adjacency_pad)
        masks.append(mask)

    return {
        'mz': torch.stack(padded_mz),
        'intensity': torch.stack(padded_intensity),
        'intensity_norm': torch.stack(padded_intensity_norm),
        'node_features': torch.stack(padded_node_features),
        'adjacency': torch.stack(padded_adjacency),
        'mask': torch.stack(masks),
        'pepmass': torch.stack([item['pepmass'] for item in batch]),
        'charge': torch.tensor([item['charge'] for item in batch]),
        'batch_size': len(batch)
    }


def create_data_loader(mgf_file: str, batch_size: int = 32, shuffle: bool = True,
                      num_workers: int = 4, **kwargs) -> DataLoader:
    """创建数据加载器"""
    dataset = MGFDataset(mgf_file, **kwargs)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                     collate_fn=collate_fn, num_workers=num_workers)
