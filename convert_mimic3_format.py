#!/usr/bin/env python3
"""
MIMIC3数据集格式转换脚本

将MIMIC3的patient_admission.pkl和admission_codes.pkl
转换为类似NYC数据集train_poi_zero.txt的序列格式
"""

import pickle
import os
import numpy as np
from collections import OrderedDict
from datetime import datetime

def load_mimic3_data(parsed_path):
    """加载MIMIC3数据文件"""
    print("加载MIMIC3数据文件...")

    with open(os.path.join(parsed_path, 'patient_admission.pkl'), 'rb') as f:
        patient_admission = pickle.load(f)

    with open(os.path.join(parsed_path, 'admission_codes.pkl'), 'rb') as f:
        admission_codes = pickle.load(f)

    print(f"✓ 加载完成: {len(patient_admission)}个病人, {len(admission_codes)}个admission记录")
    return patient_admission, admission_codes

def convert_patient_sequences(patient_admission, admission_codes, code_map=None):
    """
    转换格式1: 每个病人作为一个序列
    将病人的历史诊断代码（除最后一次）合并成输入序列
    最后一次admission的诊断代码作为预测目标
    """
    print("转换格式1: 病人级序列（历史序列 -> 预测最后一次）...")

    patient_sequences = []

    for patient_id, admissions in patient_admission.items():
        if len(admissions) < 2:
            continue  # 跳过只有一次就诊的病人（无法构建预测任务）

        patient_sequence = []

        # 按时间排序admissions
        sorted_admissions = sorted(admissions, key=lambda x: x['adm_time'])

        # 只使用前面的admission构建输入序列，最后一次作为预测目标
        for admission in sorted_admissions[:-1]:  # 排除最后一次admission
            adm_id = admission['adm_id']
            codes = admission_codes.get(adm_id, [])

            # 如果有code_map，进行编码转换
            if code_map:
                codes = [code_map.get(code, -1) for code in codes if code_map.get(code, -1) != -1]

            patient_sequence.extend(codes)

        if patient_sequence:  # 只保留有历史诊断记录的病人
            patient_sequences.append(patient_sequence)

    print(f"✓ 生成 {len(patient_sequences)} 个病人输入序列（不包含最后一次admission）")
    return patient_sequences

def convert_admission_sequences(patient_admission, admission_codes, code_map=None):
    """
    转换格式2: 每个admission作为一个序列
    将每个admission的诊断代码作为独立序列
    """
    print("转换格式2: admission级序列...")

    admission_sequences = []

    for patient_id, admissions in patient_admission.items():
        # 按时间排序admissions
        sorted_admissions = sorted(admissions, key=lambda x: x['adm_time'])

        for admission in sorted_admissions:
            adm_id = admission['adm_id']
            codes = admission_codes.get(adm_id, [])

            # 如果有code_map，进行编码转换
            if code_map:
                codes = [code_map.get(code, -1) for code in codes if code_map.get(code, -1) != -1]

            if codes:  # 只保留有诊断记录的admission
                admission_sequences.append(codes)

    print(f"✓ 生成 {len(admission_sequences)} 个admission序列")
    return admission_sequences

def convert_temporal_sequences(patient_admission, admission_codes, code_map=None, max_visits=10):
    """
    转换格式3: 时序序列（历史序列 -> 最后一次作为标签）
    将每个病人的诊断历史按时间分组，最后一次admission作为预测目标
    """
    print("转换格式3: 时序序列（历史 -> 预测最后一次）...")

    temporal_sequences = []

    for patient_id, admissions in patient_admission.items():
        if len(admissions) < 2:  # 跳过只有一次就诊的病人
            continue

        # 按时间排序
        sorted_admissions = sorted(admissions, key=lambda x: x['adm_time'])

        patient_temporal = []

        # 只使用前面的admission构建时序序列，最后一次作为预测目标
        for i, admission in enumerate(sorted_admissions[:-1]):  # 排除最后一次
            if i >= max_visits:  # 限制最大访问次数
                break

            adm_id = admission['adm_id']
            codes = admission_codes.get(adm_id, [])

            # 如果有code_map，进行编码转换
            if code_map:
                codes = [code_map.get(code, -1) for code in codes if code_map.get(code, -1) != -1]

            if codes:
                patient_temporal.append(codes)

        if len(patient_temporal) >= 1:  # 只保留有历史序列的病人
            temporal_sequences.append(patient_temporal)

    print(f"✓ 生成 {len(temporal_sequences)} 个时序序列（不包含最后一次admission）")
    return temporal_sequences

def save_sequences(sequences, output_path, format_name):
    """保存序列数据"""
    print(f"保存{format_name}到: {output_path}")
    with open(output_path, 'wb') as f:
        pickle.dump(sequences, f)
    print(f"✓ 保存完成: {len(sequences)} 个序列")

def main():
    """主函数"""
    print("=" * 60)
    print("MIMIC3数据集格式转换工具")
    print("=" * 60)

    # 数据路径
    parsed_path = 'healthcare/data/mimic3/parsed'
    encoded_path = 'healthcare/data/mimic3/encoded'
    output_dir = 'healthcare/data/mimic3/converted'

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 加载数据
    patient_admission, admission_codes = load_mimic3_data(parsed_path)

    # 可选：加载code_map进行编码转换
    code_map = None
    if os.path.exists(os.path.join(encoded_path, 'code_map.pkl')):
        with open(os.path.join(encoded_path, 'code_map.pkl'), 'rb') as f:
            code_map = pickle.load(f)
        print(f"✓ 加载code_map: {len(code_map)} 个诊断代码映射")

    print("\n" + "=" * 40)
    print("开始格式转换...")
    print("=" * 40)

    # 转换格式1: 病人级序列
    patient_sequences = convert_patient_sequences(
        patient_admission, admission_codes, code_map
    )
    save_sequences(
        patient_sequences,
        os.path.join(output_dir, 'mimic3_patient_sequences.pkl'),
        "病人级序列"
    )

    # 转换格式2: admission级序列
    admission_sequences = convert_admission_sequences(
        patient_admission, admission_codes, code_map
    )
    save_sequences(
        admission_sequences,
        os.path.join(output_dir, 'mimic3_admission_sequences.pkl'),
        "admission级序列"
    )

    # 转换格式3: 时序序列
    temporal_sequences = convert_temporal_sequences(
        patient_admission, admission_codes, code_map
    )
    save_sequences(
        temporal_sequences,
        os.path.join(output_dir, 'mimic3_temporal_sequences.pkl'),
        "时序序列"
    )

    print("\n" + "=" * 40)
    print("转换完成！生成的文件:")
    print("=" * 40)
    print("1. mimic3_patient_sequences.pkl    - 每个病人作为一个长序列")
    print("2. mimic3_admission_sequences.pkl  - 每个admission作为一个序列")
    print("3. mimic3_temporal_sequences.pkl   - 每个病人作为时序序列列表")
    print()
    print("文件保存在:", output_dir)

    # 显示统计信息
    print("\n" + "=" * 40)
    print("统计信息:")
    print("=" * 40)
    print(f"原始病人数量: {len(patient_admission)}")
    print(f"原始admission数量: {len(admission_codes)}")
    print(f"病人级序列数量: {len(patient_sequences)}")
    print(f"admission级序列数量: {len(admission_sequences)}")
    print(f"时序序列数量: {len(temporal_sequences)}")

    # 计算平均序列长度
    if patient_sequences:
        avg_patient_len = sum(len(seq) for seq in patient_sequences) / len(patient_sequences)
        print(f"平均病人序列长度: {avg_patient_len:.1f}")
    if admission_sequences:
        avg_admission_len = sum(len(seq) for seq in admission_sequences) / len(admission_sequences)
        print(f"平均admission序列长度: {avg_admission_len:.1f}")
def regenerate_dataset_splits():
    """
    重新生成基于修复后序列数据的训练/验证/测试划分

    这个函数用于在修复convert_patient_sequences后，重新生成正确的
    训练/验证/测试数据集划分，确保不包含最后一次admission的诊断代码
    """
    print("=" * 60)
    print("重新生成MIMIC3数据集划分")
    print("=" * 60)
    print()

    import pickle
    import os

    # 1. 读取pids划分
    print("1. 读取pids划分...")
    pids_file = 'healthcare/data/mimic3/encoded/pids.pkl'
    if not os.path.exists(pids_file):
        print(f"❌ 找不到pids文件: {pids_file}")
        return False

    with open(pids_file, 'rb') as f:
        pids_data = pickle.load(f)

    train_pids = pids_data['train_pids']
    valid_pids = pids_data['valid_pids']
    test_pids = pids_data['test_pids']

    print(f"   训练集: {len(train_pids)}个患者")
    print(f"   验证集: {len(valid_pids)}个患者")
    print(f"   测试集: {len(test_pids)}个患者")

    # 2. 读取修复后的完整序列数据
    print("\n2. 读取修复后的完整序列数据...")
    sequences_file = 'healthcare/data/mimic3/converted/mimic3_patient_sequences.pkl'
    if not os.path.exists(sequences_file):
        print(f"❌ 找不到序列文件: {sequences_file}")
        print("   请先运行主函数生成修复后的序列数据")
        return False

    with open(sequences_file, 'rb') as f:
        full_sequences = pickle.load(f)

    print(f"   完整序列: {len(full_sequences)}个")

    # 3. 建立患者ID到序列索引的映射
    print("\n3. 建立患者ID到序列索引的映射...")

    # 读取原始病人数据以建立ID映射
    patient_file = 'healthcare/data/mimic3/parsed/patient_admission.pkl'
    if not os.path.exists(patient_file):
        print(f"❌ 找不到病人数据文件: {patient_file}")
        return False

    with open(patient_file, 'rb') as f:
        patient_admission = pickle.load(f)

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

    print("\n" + "=" * 40)
    print("✅ 数据集划分重新生成完成！")
    print("=" * 40)
    print("\n📝 注意事项:")
    print("   • 输入序列只包含历史诊断（不含最后一次admission）")
    print("   • 标签数据对应最后一次admission的诊断")
    print("   • 现在可以安全地开始训练")

    return True


def regenerate_temporal_splits():
    """
    重新生成时序序列数据的训练/验证/测试划分
    基于修复后的时序序列数据，确保不包含最后一次admission
    """
    print("=" * 60)
    print("重新生成MIMIC3时序序列数据集划分")
    print("=" * 60)
    print()

    import pickle
    import os

    # 1. 读取pids划分
    print("1. 读取pids划分...")
    pids_file = 'healthcare/data/mimic3/encoded/pids.pkl'
    if not os.path.exists(pids_file):
        print(f"❌ 找不到pids文件: {pids_file}")
        return False

    with open(pids_file, 'rb') as f:
        pids_data = pickle.load(f)

    train_pids = pids_data['train_pids']
    valid_pids = pids_data['valid_pids']
    test_pids = pids_data['test_pids']

    print(f"   训练集: {len(train_pids)}个患者")
    print(f"   验证集: {len(valid_pids)}个患者")
    print(f"   测试集: {len(test_pids)}个患者")

    # 2. 读取修复后的时序序列数据
    print("\n2. 读取修复后的时序序列数据...")
    sequences_file = 'healthcare/data/mimic3/converted/mimic3_temporal_sequences.pkl'
    if not os.path.exists(sequences_file):
        print(f"❌ 找不到时序序列文件: {sequences_file}")
        print("   请先运行主函数生成修复后的时序序列数据")
        return False

    with open(sequences_file, 'rb') as f:
        full_temporal_sequences = pickle.load(f)

    print(f"   完整时序序列: {len(full_temporal_sequences)}个")

    # 3. 建立患者ID到序列索引的映射
    print("\n3. 建立患者ID到序列索引的映射...")
    patient_file = 'healthcare/data/mimic3/parsed/patient_admission.pkl'
    if not os.path.exists(patient_file):
        print(f"❌ 找不到病人数据文件: {patient_file}")
        return False

    with open(patient_file, 'rb') as f:
        patient_admission = pickle.load(f)

    patient_ids = list(patient_admission.keys())
    pid_to_index = {pid: idx for idx, pid in enumerate(patient_ids)}

    print(f"   映射建立完成，共{len(pid_to_index)}个患者")

    # 4. 根据pids重新划分时序序列
    print("\n4. 根据pids重新划分时序序列...")

    train_temporal = []
    valid_temporal = []
    test_temporal = []

    # 训练集
    train_found = 0
    for pid in train_pids:
        if pid in pid_to_index:
            idx = pid_to_index[pid]
            if idx < len(full_temporal_sequences):
                train_temporal.append(full_temporal_sequences[idx])
                train_found += 1

    # 验证集
    valid_found = 0
    for pid in valid_pids:
        if pid in pid_to_index:
            idx = pid_to_index[pid]
            if idx < len(full_temporal_sequences):
                valid_temporal.append(full_temporal_sequences[idx])
                valid_found += 1

    # 测试集
    test_found = 0
    for pid in test_pids:
        if pid in pid_to_index:
            idx = pid_to_index[pid]
            if idx < len(full_temporal_sequences):
                test_temporal.append(full_temporal_sequences[idx])
                test_found += 1

    print(f"   训练集: {len(train_temporal)}/{len(train_pids)} (找到/总数)")
    print(f"   验证集: {len(valid_temporal)}/{len(valid_pids)} (找到/总数)")
    print(f"   测试集: {len(test_temporal)}/{len(test_pids)} (找到/总数)")

    # 验证数据完整性
    total_found = len(train_temporal) + len(valid_temporal) + len(test_temporal)
    total_expected = len(train_pids) + len(valid_pids) + len(test_pids)

    if total_found != total_expected:
        print(f"\n⚠️  警告: 数据不完整! 期望{total_expected}个，找到{total_found}个")
        return False

    # 5. 保存新的时序序列划分文件
    print("\n5. 保存新的时序序列划分文件...")

    # 确保目录存在
    split_path = 'healthcare/data/mimic3/converted/temporal_split'
    if not os.path.exists(split_path):
        os.makedirs(split_path)
        print(f"   创建目录: {split_path}")

    # 保存训练集
    train_file = os.path.join(split_path, 'train_temporal_sequences.pkl')
    with open(train_file, 'wb') as f:
        pickle.dump(train_temporal, f)
    print(f"   ✅ 训练集时序序列已保存: {train_file}")

    # 保存验证集
    valid_file = os.path.join(split_path, 'valid_temporal_sequences.pkl')
    with open(valid_file, 'wb') as f:
        pickle.dump(valid_temporal, f)
    print(f"   ✅ 验证集时序序列已保存: {valid_file}")

    # 保存测试集
    test_file = os.path.join(split_path, 'test_temporal_sequences.pkl')
    with open(test_file, 'wb') as f:
        pickle.dump(test_temporal, f)
    print(f"   ✅ 测试集时序序列已保存: {test_file}")

    # 6. 生成时序序列统计信息
    print("\n6. 时序序列数据集统计信息:")

    def print_temporal_stats(name, sequences):
        if sequences:
            # 每个病人的admission数量
            patient_adm_counts = [len(seq) for seq in sequences]
            # 每个admission的诊断数量
            adm_diag_counts = [len(adm) for seq in sequences for adm in seq]

            print(f"   {name}:")
            print(f"     病人数量: {len(sequences)}")
            print(f"     平均每个病人admission数: {sum(patient_adm_counts)/len(patient_adm_counts):.1f}")
            print(f"     admission数量范围: {min(patient_adm_counts)} - {max(patient_adm_counts)}")
            print(f"     平均每个admission诊断数: {sum(adm_diag_counts)/len(adm_diag_counts):.1f}")
            print(f"     诊断数量范围: {min(adm_diag_counts)} - {max(adm_diag_counts)}")
            print(f"     总admission数: {sum(patient_adm_counts)}")
            print(f"     总诊断数: {sum(adm_diag_counts)}")

    print_temporal_stats("训练集", train_temporal)
    print_temporal_stats("验证集", valid_temporal)
    print_temporal_stats("测试集", test_temporal)

    print("\n" + "=" * 40)
    print("✅ 时序序列数据集划分重新生成完成！")
    print("=" * 40)
    print("\n📝 时序序列特点:")
    print("   • 输入: 历史admission序列（不含最后一次）")
    print("   • 标签: 最后一次admission的诊断")
    print("   • 格式: [[adm1_codes], [adm2_codes], ...]")
    print("   • 用途: 时序疾病预测任务")

    return True


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--regenerate-splits":
        # 只重新生成划分
        print("只执行数据集划分重新生成...")
        regenerate_dataset_splits()
    elif len(sys.argv) > 1 and sys.argv[1] == "--regenerate-temporal":
        # 只重新生成时序序列划分
        print("只执行时序序列数据集划分重新生成...")
        regenerate_temporal_splits()
    elif len(sys.argv) > 1 and sys.argv[1] == "--full":
        # 执行完整流程：先转换格式，再重新划分
        print("执行完整流程：格式转换 + 数据集划分...")
        main()
        regenerate_dataset_splits()
        regenerate_temporal_splits()
    else:
        # 默认执行主流程
        main()
