#!/usr/bin/env python3
"""
测试数据加载器
"""

import sys
import torch
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from data.mgf_loader import create_data_loader


def test_data_loader():
    """测试数据加载器"""
    mgf_file = "/fs/hdd/share/chenzx/HLA_Datat_Mgf/HLA_I_93_allele/train_dataset.mgf"

    print(f"Testing data loader with file: {mgf_file}")

    # 检查文件是否存在
    if not Path(mgf_file).exists():
        print(f"Warning: MGF file {mgf_file} does not exist. Creating a small test file...")

        # 创建测试MGF文件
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

        test_file = project_root / "test_data.mgf"
        with open(test_file, 'w') as f:
            f.write(test_content)

        mgf_file = str(test_file)
        print(f"Created test file: {mgf_file}")

    # 创建数据加载器
    try:
        dataloader = create_data_loader(
            mgf_file=mgf_file,
            batch_size=2,
            shuffle=False,
            num_workers=0,  # 测试时使用0个worker
            min_peaks=3,
            max_peaks=10,
            mz_range=(50.0, 1000.0)
        )

        print("DataLoader created successfully!")

        # 测试数据加载
        print("Testing data iteration...")
        for batch_idx, batch in enumerate(dataloader):
            print(f"\nBatch {batch_idx}:")
            print(f"  Batch size: {batch['batch_size']}")
            print(f"  MZ shape: {batch['mz'].shape}")
            print(f"  Intensity shape: {batch['intensity'].shape}")
            print(f"  Node features shape: {batch['node_features'].shape}")
            print(f"  Adjacency shape: {batch['adjacency'].shape}")
            print(f"  Mask shape: {batch['mask'].shape}")

            # 显示第一个谱图的详细信息
            if batch['batch_size'] > 0:
                first_mask = batch['mask'][0]
                valid_peaks = batch['mz'][0][first_mask].shape[0]
                print(f"  First spectrum has {valid_peaks} valid peaks")

                # 显示峰数据
                mz_vals = batch['mz'][0][first_mask][:5]  # 前5个峰
                int_vals = batch['intensity'][0][first_mask][:5]
                print(f"  Sample peaks - MZ: {mz_vals.tolist()}, Intensity: {int_vals.tolist()}")

            if batch_idx >= 2:  # 只测试前3个批次
                break

        print("\nData loader test completed successfully!")

    except Exception as e:
        print(f"Error testing data loader: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_data_loader()
