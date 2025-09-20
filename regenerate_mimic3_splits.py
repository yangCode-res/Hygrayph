#!/usr/bin/env python3
"""
MIMIC3数据集划分重新生成脚本

用于在修复convert_patient_sequences后，重新生成正确的
训练/验证/测试数据集划分，确保不包含最后一次admission的诊断代码

使用方法:
    python regenerate_mimic3_splits.py              # 重新生成划分
    python regenerate_mimic3_splits.py --verify     # 验证当前划分
    python regenerate_mimic3_splits.py --stats      # 显示统计信息
"""

import pickle
import os
import sys
import numpy as np

def load_pids_data():
    """加载pids划分数据"""
    pids_file = 'healthcare/data/mimic3/encoded/pids.pkl'
    if not os.path.exists(pids_file):
        print(f"❌ 找不到pids文件: {pids_file}")
        return None

    with open(pids_file, 'rb') as f:
        pids_data = pickle.load(f)

    return pids_data

def load_sequences_data():
    """加载修复后的序列数据"""
    sequences_file = 'healthcare/data/mimic3/converted/mimic3_patient_sequences.pkl'
    if not os.path.exists(sequences_file):
        print(f"❌ 找不到序列文件: {sequences_file}")
        print("   请先运行 convert_mimic3_format.py 生成修复后的序列数据")
        return None

    with open(sequences_file, 'rb') as f:
        sequences = pickle.load(f)

    return sequences

def load_patient_admission():
    """加载原始病人数据"""
    patient_file = 'healthcare/data/mimic3/parsed/patient_admission.pkl'
    if not os.path.exists(patient_file):
        print(f"❌ 找不到病人数据文件: {patient_file}")
        return None

    with open(patient_file, 'rb') as f:
        patient_admission = pickle.load(f)

    return patient_admission

def regenerate_splits():
    """重新生成数据集划分"""
    print("=" * 60)
    print("重新生成MIMIC3数据集划分")
    print("=" * 60)
    print()

    # 1. 读取pids划分
    print("1. 读取pids划分...")
    pids_data = load_pids_data()
    if pids_data is None:
        return False

    train_pids = pids_data['train_pids']
    valid_pids = pids_data['valid_pids']
    test_pids = pids_data['test_pids']

    print(f"   训练集: {len(train_pids)}个患者")
    print(f"   验证集: {len(valid_pids)}个患者")
    print(f"   测试集: {len(test_pids)}个患者")

    # 2. 读取修复后的完整序列数据
    print("\n2. 读取修复后的完整序列数据...")
    full_sequences = load_sequences_data()
    if full_sequences is None:
        return False

    print(f"   完整序列: {len(full_sequences)}个")

    # 3. 建立患者ID到序列索引的映射
    print("\n3. 建立患者ID到序列索引的映射...")
    patient_admission = load_patient_admission()
    if patient_admission is None:
        return False

    patient_ids = list(patient_admission.keys())
    pid_to_index = {pid: idx for idx, pid in enumerate(patient_ids)}

    print(f"   映射建立完成，共{len(pid_to_index)}个患者")

    # 4. 根据pids重新划分数据
    print("\n4. 根据pids重新划分数据...")

    train_sequences = []
    valid_sequences = []
    test_sequences = []

    # 训练集
    train_found = 0
    for pid in train_pids:
        if pid in pid_to_index:
            idx = pid_to_index[pid]
            if idx < len(full_sequences):
                train_sequences.append(full_sequences[idx])
                train_found += 1

    # 验证集
    valid_found = 0
    for pid in valid_pids:
        if pid in pid_to_index:
            idx = pid_to_index[pid]
            if idx < len(full_sequences):
                valid_sequences.append(full_sequences[idx])
                valid_found += 1

    # 测试集
    test_found = 0
    for pid in test_pids:
        if pid in pid_to_index:
            idx = pid_to_index[pid]
            if idx < len(full_sequences):
                test_sequences.append(full_sequences[idx])
                test_found += 1

    print(f"   训练集: {len(train_sequences)}/{len(train_pids)} (找到/总数)")
    print(f"   验证集: {len(valid_sequences)}/{len(valid_pids)} (找到/总数)")
    print(f"   测试集: {len(test_sequences)}/{len(test_pids)} (找到/总数)")

    # 验证数据完整性
    total_found = len(train_sequences) + len(valid_sequences) + len(test_sequences)
    total_expected = len(train_pids) + len(valid_pids) + len(test_pids)

    if total_found != total_expected:
        print(f"\n⚠️  警告: 数据不完整! 期望{total_expected}个，找到{total_found}个")
        return False

    # 5. 保存新的划分文件
    print("\n5. 保存新的划分文件...")

    # 确保目录存在
    split_path = 'healthcare/data/mimic3/converted/split'
    if not os.path.exists(split_path):
        os.makedirs(split_path)
        print(f"   创建目录: {split_path}")

    # 保存训练集
    train_file = os.path.join(split_path, 'train_patient_sequences.pkl')
    with open(train_file, 'wb') as f:
        pickle.dump(train_sequences, f)
    print(f"   ✅ 训练集已保存: {train_file}")

    # 保存验证集
    valid_file = os.path.join(split_path, 'valid_patient_sequences.pkl')
    with open(valid_file, 'wb') as f:
        pickle.dump(valid_sequences, f)
    print(f"   ✅ 验证集已保存: {valid_file}")

    # 保存测试集
    test_file = os.path.join(split_path, 'test_patient_sequences.pkl')
    with open(test_file, 'wb') as f:
        pickle.dump(test_sequences, f)
    print(f"   ✅ 测试集已保存: {test_file}")

    # 6. 生成统计信息
    print("\n6. 数据集统计信息:")
    print_dataset_stats(train_sequences, valid_sequences, test_sequences)

    print("\n" + "=" * 40)
    print("✅ 数据集划分重新生成完成！")
    print("=" * 40)
    print("\n📝 注意事项:")
    print("   • 输入序列只包含历史诊断（不含最后一次admission）")
    print("   • 标签数据对应最后一次admission的诊断")
    print("   • 现在可以安全地开始训练")

    return True

def print_dataset_stats(train_sequences, valid_sequences, test_sequences):
    """打印数据集统计信息"""
    def print_stats(name, sequences):
        if sequences:
            lengths = [len(seq) for seq in sequences]
            print(f"   {name}:")
            print(f"     序列数量: {len(sequences)}")
            print(f"     平均长度: {sum(lengths)/len(lengths):.1f}")
            print(f"     长度范围: {min(lengths)} - {max(lengths)}")
            print(f"     总诊断数: {sum(lengths)}")

    print_stats("训练集", train_sequences)
    print_stats("验证集", valid_sequences)
    print_stats("测试集", test_sequences)

def verify_current_splits():
    """验证当前数据集划分的正确性"""
    print("=" * 60)
    print("验证当前MIMIC3数据集划分")
    print("=" * 60)
    print()

    # 检查文件是否存在
    split_path = 'healthcare/data/mimic3/converted/split'
    files = ['train_patient_sequences.pkl', 'valid_patient_sequences.pkl', 'test_patient_sequences.pkl']

    missing_files = []
    for file in files:
        if not os.path.exists(os.path.join(split_path, file)):
            missing_files.append(file)

    if missing_files:
        print(f"❌ 缺少以下文件: {missing_files}")
        print("   请先运行重新生成划分的命令")
        return False

    # 加载数据
    print("1. 加载数据集划分文件...")
    with open(os.path.join(split_path, 'train_patient_sequences.pkl'), 'rb') as f:
        train_sequences = pickle.load(f)
    with open(os.path.join(split_path, 'valid_patient_sequences.pkl'), 'rb') as f:
        valid_sequences = pickle.load(f)
    with open(os.path.join(split_path, 'test_patient_sequences.pkl'), 'rb') as f:
        test_sequences = pickle.load(f)

    print(f"   训练集: {len(train_sequences)}个序列")
    print(f"   验证集: {len(valid_sequences)}个序列")
    print(f"   测试集: {len(test_sequences)}个序列")

    # 验证数据完整性
    print("\n2. 验证数据完整性...")
    total_sequences = len(train_sequences) + len(valid_sequences) + len(test_sequences)
    print(f"   总序列数: {total_sequences}")

    # 检查是否有空序列
    empty_count = sum(1 for seq in train_sequences + valid_sequences + test_sequences if len(seq) == 0)
    if empty_count > 0:
        print(f"   ⚠️  发现{empty_count}个空序列")

    # 验证与标签数据的一致性
    print("\n3. 验证与标签数据的一致性...")
    try:
        train_labels = np.load('healthcare/data/mimic3/standard/train/code_y.npz')
        labels_matrix = np.zeros((6000, 4880), dtype=np.float32)

        for i in range(len(train_labels['idx'][0])):
            sample_id = train_labels['idx'][0][i]
            disease_id = train_labels['idx'][1][i]
            if sample_id < 6000 and disease_id < 4880:
                labels_matrix[sample_id, disease_id] = 1.0

        print(f"   训练标签矩阵形状: {labels_matrix.shape}")
        print(f"   训练标签覆盖: {np.sum(labels_matrix[:len(train_sequences)] > 0)}个非零标签")

    except Exception as e:
        print(f"   ⚠️  标签数据验证失败: {e}")

    # 显示统计信息
    print("\n4. 数据集统计信息:")
    print_dataset_stats(train_sequences, valid_sequences, test_sequences)

    print("\n" + "=" * 40)
    print("✅ 数据集划分验证完成！")
    print("=" * 40)

    return True

def show_statistics():
    """显示数据集统计信息"""
    print("=" * 60)
    print("MIMIC3数据集统计信息")
    print("=" * 60)
    print()

    try:
        # 加载数据
        split_path = 'healthcare/data/mimic3/converted/split'
        with open(os.path.join(split_path, 'train_patient_sequences.pkl'), 'rb') as f:
            train_sequences = pickle.load(f)
        with open(os.path.join(split_path, 'valid_patient_sequences.pkl'), 'rb') as f:
            valid_sequences = pickle.load(f)
        with open(os.path.join(split_path, 'test_patient_sequences.pkl'), 'rb') as f:
            test_sequences = pickle.load(f)

        print_dataset_stats(train_sequences, valid_sequences, test_sequences)

        # 额外的统计
        print("\n5. 额外统计:")

        all_sequences = train_sequences + valid_sequences + test_sequences
        all_lengths = [len(seq) for seq in all_sequences]

        print(f"   总体序列数量: {len(all_sequences)}")
        print(f"   总体平均长度: {sum(all_lengths)/len(all_lengths):.1f}")
        print(f"   总体长度范围: {min(all_lengths)} - {max(all_lengths)}")

        # 长度分布
        length_bins = [0, 5, 10, 20, 50, 100, float('inf')]
        length_labels = ['1-5', '6-10', '11-20', '21-50', '51-100', '100+']

        print("   序列长度分布:")
        for i in range(len(length_bins)-1):
            count = sum(1 for length in all_lengths
                       if length > length_bins[i] and length <= length_bins[i+1])
            percentage = count / len(all_lengths) * 100
            print(f"     {length_labels[i]}: {count} ({percentage:.1f}%)")

    except Exception as e:
        print(f"❌ 统计信息获取失败: {e}")
        return False

    return True

def main():
    """主函数"""
    if len(sys.argv) > 1:
        if sys.argv[1] == '--verify':
            verify_current_splits()
        elif sys.argv[1] == '--stats':
            show_statistics()
        else:
            print("未知参数。使用方法:")
            print("  python regenerate_mimic3_splits.py          # 重新生成划分")
            print("  python regenerate_mimic3_splits.py --verify # 验证当前划分")
            print("  python regenerate_mimic3_splits.py --stats  # 显示统计信息")
    else:
        regenerate_splits()

if __name__ == "__main__":
    main()
