#!/usr/bin/env python3
"""
MIMIC3转换数据使用示例

演示如何使用转换后的MIMIC3数据集
"""

import pickle
import os
import numpy as np

def load_converted_data(data_dir):
    """加载转换后的数据"""
    print("加载转换后的MIMIC3数据...")

    with open(os.path.join(data_dir, 'mimic3_patient_sequences.pkl'), 'rb') as f:
        patient_sequences = pickle.load(f)

    with open(os.path.join(data_dir, 'mimic3_admission_sequences.pkl'), 'rb') as f:
        admission_sequences = pickle.load(f)

    with open(os.path.join(data_dir, 'mimic3_temporal_sequences.pkl'), 'rb') as f:
        temporal_sequences = pickle.load(f)

    return patient_sequences, admission_sequences, temporal_sequences

def demonstrate_usage():
    """演示数据使用"""
    data_dir = 'healthcare/data/mimic3/converted'

    if not os.path.exists(data_dir):
        print("错误: 转换后的数据文件不存在，请先运行convert_mimic3_format.py")
        return

    patient_sequences, admission_sequences, temporal_sequences = load_converted_data(data_dir)

    print("\n" + "=" * 60)
    print("MIMIC3转换数据使用示例")
    print("=" * 60)

    print("\n1. 病人级序列使用示例:")
    print("-" * 40)
    print("适用于: 长期疾病轨迹分析，病人整体健康状况评估")

    # 选择一个中等长度的序列进行展示
    sample_idx = 100
    sample_sequence = patient_sequences[sample_idx]

    print(f"示例病人 {sample_idx}:")
    print(f"  总诊断数量: {len(sample_sequence)}")
    print(f"  诊断序列: {sample_sequence[:20]}..." if len(sample_sequence) > 20 else f"  诊断序列: {sample_sequence}")

    # 分析诊断分布
    from collections import Counter
    diag_counts = Counter(sample_sequence)
    most_common = diag_counts.most_common(5)
    print(f"  最常出现的诊断: {most_common}")

    print("\n2. admission级序列使用示例:")
    print("-" * 40)
    print("适用于: 单次就诊分析，短期疾病组合模式")

    sample_admission = admission_sequences[50]
    print(f"示例admission: {sample_admission}")
    print(f"  诊断数量: {len(sample_admission)}")

    # 分析共现模式
    if len(sample_admission) > 1:
        print("  诊断共现分析:")
        for i in range(len(sample_admission)):
            for j in range(i+1, len(sample_admission)):
                print(f"    诊断{sample_admission[i]} ↔ 诊断{sample_admission[j]}")

    print("\n3. 时序序列使用示例:")
    print("-" * 40)
    print("适用于: 疾病演化分析，时间序列预测")

    sample_temporal = temporal_sequences[200]
    print(f"示例病人时序序列: {len(sample_temporal)}个时间点")

    for i, time_point in enumerate(sample_temporal):
        print(f"  时间点{i+1}: {len(time_point)}个诊断 - {time_point[:5]}..."
              if len(time_point) > 5 else f"  时间点{i+1}: {len(time_point)}个诊断 - {time_point}")

    print("\n4. 数据集统计:")
    print("-" * 40)
    print(f"病人级序列总数: {len(patient_sequences)}")
    print(f"admission级序列总数: {len(admission_sequences)}")
    print(f"时序序列总数: {len(temporal_sequences)}")

    # 计算各种统计信息
    patient_lengths = [len(seq) for seq in patient_sequences]
    admission_lengths = [len(seq) for seq in admission_sequences]

    print("\n病人序列统计:")
    print(f"  平均长度: {np.mean(patient_lengths):.1f}")
    print(f"  最大长度: {np.max(patient_lengths)}")
    print(f"  最小长度: {np.min(patient_lengths)}")

    print("\nadmission序列统计:")
    print(f"  平均长度: {np.mean(admission_lengths):.1f}")
    print(f"  最大长度: {np.max(admission_lengths)}")
    print(f"  最小长度: {np.min(admission_lengths)}")

    print("\n5. 实际应用场景:")
    print("-" * 40)
    print("• 疾病预测: 使用时序序列预测未来诊断")
    print("• 相似性搜索: 基于病人序列找相似病例")
    print("• 聚类分析: 对admission序列进行疾病模式聚类")
    print("• 图神经网络: 构建诊断共现图")

    print("\n6. 划分后的数据使用示例:")
    print("-" * 40)

    # 加载划分后的数据
    split_dir = 'healthcare/data/mimic3/converted/split'

    if os.path.exists(split_dir):
        print("✅ 使用标准划分后的数据:")

        with open(os.path.join(split_dir, 'train_patient_sequences.pkl'), 'rb') as f:
            train_sequences = pickle.load(f)
        with open(os.path.join(split_dir, 'valid_patient_sequences.pkl'), 'rb') as f:
            valid_sequences = pickle.load(f)
        with open(os.path.join(split_dir, 'test_patient_sequences.pkl'), 'rb') as f:
            test_sequences = pickle.load(f)

        print(f"  训练集: {len(train_sequences)}个序列")
        print(f"  验证集: {len(valid_sequences)}个序列")
        print(f"  测试集: {len(test_sequences)}个序列")

        # 展示划分后的数据统计
        print("\n划分后数据集统计:")
        datasets = [
            ("训练集", train_sequences),
            ("验证集", valid_sequences),
            ("测试集", test_sequences)
        ]

        for name, sequences in datasets:
            lengths = [len(seq) for seq in sequences]
            print(f"  {name}:")
            print(f"    平均长度: {np.mean(lengths):.1f}")
            print(f"    最大长度: {np.max(lengths)}")
            print(f"    最小长度: {np.min(lengths)}")

    else:
        print("⚠️ 未找到划分后的数据，使用原始数据")

    print("\n7. PyTorch数据加载器示例:")
    print("-" * 40)
    print("""
# 导入必要的库
import torch
from torch.utils.data import Dataset, DataLoader

# 定义病人序列数据集类
class PatientSequenceDataset(Dataset):
    def __init__(self, sequences, max_len=100, padding_idx=0):
        self.sequences = sequences
        self.max_len = max_len
        self.padding_idx = padding_idx

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx][:self.max_len]  # 截断
        # 填充到固定长度
        padded_seq = seq + [self.padding_idx] * (self.max_len - len(seq))
        # 转换为张量
        seq_tensor = torch.tensor(padded_seq, dtype=torch.long)
        # 创建mask (1表示真实数据，0表示填充)
        mask = torch.tensor([1] * len(seq) + [0] * (self.max_len - len(seq)), dtype=torch.bool)
        return {
            'sequence': seq_tensor,
            'mask': mask,
            'length': len(seq)
        }

# 使用示例
if os.path.exists('healthcare/data/mimic3/converted/split'):
    # 加载划分后的数据
    with open('healthcare/data/mimic3/converted/split/train_patient_sequences.pkl', 'rb') as f:
        train_sequences = pickle.load(f)
    with open('healthcare/data/mimic3/converted/split/valid_patient_sequences.pkl', 'rb') as f:
        valid_sequences = pickle.load(f)
    with open('healthcare/data/mimic3/converted/split/test_patient_sequences.pkl', 'rb') as f:
        test_sequences = pickle.load(f)
else:
    # 使用原始数据 (仅用于演示)
    train_sequences = patient_sequences[:int(0.8 * len(patient_sequences))]
    valid_sequences = patient_sequences[int(0.8 * len(patient_sequences)):int(0.9 * len(patient_sequences))]
    test_sequences = patient_sequences[int(0.9 * len(patient_sequences)):]

# 创建数据集实例
max_len = 50
batch_size = 32

train_dataset = PatientSequenceDataset(train_sequences, max_len=max_len)
valid_dataset = PatientSequenceDataset(valid_sequences, max_len=max_len)
test_dataset = PatientSequenceDataset(test_sequences, max_len=max_len)

# 创建数据加载器
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

print(f"训练数据加载器批次数量: {len(train_loader)}")
print(f"验证数据加载器批次数量: {len(valid_loader)}")
print(f"测试数据加载器批次数量: {len(test_loader)}")

# 使用数据加载器进行训练
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

for batch_idx, batch in enumerate(train_loader):
    sequences = batch['sequence'].to(device)  # (batch_size, max_len)
    masks = batch['mask'].to(device)           # (batch_size, max_len)
    lengths = batch['length'].to(device)       # (batch_size,)

    # 你的模型训练代码
    # outputs = model(sequences, masks)
    # loss = criterion(outputs, targets)
    # ...

    if batch_idx >= 2:  # 只展示前3个批次
        break
    """)

if __name__ == "__main__":
    demonstrate_usage()
