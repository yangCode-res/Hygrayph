#!/usr/bin/env python3
"""
MIMIC3疾病诊断预测数据集测试脚本
"""

import torch
from torch.utils.data import DataLoader
from dataset import POIDataset, collate_fn_4sq

def test_mimic3_dataset():
    """测试MIMIC3疾病诊断预测数据集"""

    # 设置测试参数
    test_args = type('Args', (), {})()
    test_args.dataset = "MIMIC3"
    test_args.distance_threshold = 2.5
    test_args.keep_rate = 1.0
    test_args.keep_rate_poi = 1.0
    test_args.use_disease_adj = True
    test_args.disease_adj_path = "healthcare/data/mimic3/standard/code_adj.npz"
    test_args.batch_size = 4

    print("=== 测试MIMIC3疾病诊断预测数据集 ===")

    # 数据集参数
    NUM_USERS = 6000
    NUM_POIS = 4880
    PADDING_IDX = 0

    print(f"数据集参数: NUM_USERS={NUM_USERS}, NUM_POIS={NUM_POIS}, PADDING_IDX={PADDING_IDX}")

    # 创建数据集
    try:
        import pickle
        import os

        # 数据格式转换函数 - 多标签预测任务
        def load_multi_label_data(patient_sequences, labels_path):
            """加载多标签数据：输入序列 + 完整的疾病标签向量"""
            sessions_dict = {}
            labels_dict = {}

            # 加载真正的多标签数据
            import numpy as np
            import scipy.sparse as sp

            print(f"加载多标签数据: {labels_path}")
            labels_data = np.load(labels_path)

            # 重构标签矩阵 (COO -> 稠密)
            row_indices = labels_data['idx'][0]    # 样本ID
            col_indices = labels_data['idx'][1]    # 疾病ID
            values = labels_data['values']         # 通常是1

            num_samples = row_indices.max() + 1
            num_diseases = col_indices.max() + 1

            # 创建标签矩阵，与模型输出维度保持一致 (4880)
            labels_matrix = np.zeros((num_samples, 4880), dtype=np.float32)
            for i in range(len(row_indices)):
                sample_id = row_indices[i]
                disease_id = col_indices[i]
                labels_matrix[sample_id, disease_id] = 1.0

            labels_data.close()

            print(f"标签矩阵形状: {labels_matrix.shape}")
            print(f"平均每样本疾病数: {labels_matrix.sum(axis=1).mean():.1f}")

            for user_id, sequence in enumerate(patient_sequences):
                if user_id >= len(labels_matrix):
                    continue

                # 多标签预测任务：使用完整序列作为输入，完整标签向量作为输出
                sessions_dict[user_id] = [sequence]  # 输入：完整的历史诊断序列
                labels_dict[user_id] = labels_matrix[user_id]  # 标签：所有疾病的存在情况

            return [sessions_dict, labels_dict]

        print("\n正在加载和转换训练数据...")
        with open("healthcare/data/mimic3/converted/split/train_patient_sequences.pkl", 'rb') as f:
            train_sequences = pickle.load(f)

        # 加载多标签数据
        train_poi_data = load_multi_label_data(train_sequences[:NUM_USERS], "healthcare/data/mimic3/standard/train/code_y.npz")

        # 创建临时文件
        temp_train_file = "temp_train_data.pkl"
        with open(temp_train_file, 'wb') as f:
            pickle.dump(train_poi_data, f)

        print("\n正在创建训练数据集...")
        train_dataset = POIDataset(
            data_filename=temp_train_file,
            pois_coos_filename=None,
            num_users=NUM_USERS,
            num_pois=NUM_POIS,
            padding_idx=PADDING_IDX,
            args=test_args,
            device=torch.device('cpu'),
            use_disease_adj=True,
            disease_adj_path=test_args.disease_adj_path
        )

        # 清理临时文件
        if os.path.exists(temp_train_file):
            os.remove(temp_train_file)
        print("✓ 训练数据集创建成功")

        print("\n正在创建测试数据集...")
        with open("healthcare/data/mimic3/converted/split/test_patient_sequences.pkl", 'rb') as f:
            test_sequences = pickle.load(f)

        # 加载多标签数据
        test_poi_data = load_multi_label_data(test_sequences[:1000], "healthcare/data/mimic3/standard/test/code_y.npz")

        # 创建临时文件
        temp_test_file = "temp_test_data.pkl"
        with open(temp_test_file, 'wb') as f:
            pickle.dump(test_poi_data, f)

        test_dataset = POIDataset(
            data_filename=temp_test_file,
            pois_coos_filename=None,
            num_users=1000,
            num_pois=NUM_POIS,
            padding_idx=PADDING_IDX,
            args=test_args,
            device=torch.device('cpu'),
            use_disease_adj=True,
            disease_adj_path=test_args.disease_adj_path
        )

        # 清理临时文件
        if os.path.exists(temp_test_file):
            os.remove(temp_test_file)
        print("✓ 测试数据集创建成功")

        # 创建数据加载器
        print("\n正在创建数据加载器...")
        train_loader = DataLoader(
            train_dataset,
            batch_size=test_args.batch_size,
            shuffle=False,
            collate_fn=lambda batch: collate_fn_4sq(batch, padding_value=PADDING_IDX)
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=test_args.batch_size,
            shuffle=False,
            collate_fn=lambda batch: collate_fn_4sq(batch, padding_value=PADDING_IDX)
        )

        print("✓ 数据加载器创建成功")

        # 测试获取批次
        print("\n正在测试数据批次...")
        for batch_idx, batch in enumerate(train_loader):
            print(f"✓ 训练批次 {batch_idx+1}: 患者数={len(batch['user_seq'])}, 序列长度={batch['user_seq'].shape[1]}")
            if batch_idx >= 2:  # 只测试前3个批次
                break

        for batch_idx, batch in enumerate(test_loader):
            print(f"✓ 测试批次 {batch_idx+1}: 患者数={len(batch['user_seq'])}, 序列长度={batch['user_seq'].shape[1]}")
            if batch_idx >= 2:  # 只测试前3个批次
                break

        # 显示邻接矩阵信息
        print("\n疾病邻接矩阵信息:")
        print(f"  矩阵形状: {train_dataset.poi_geo_graph.shape}")
        print(f"  数据类型: {train_dataset.poi_geo_graph.dtype}")
        print(f"  存储格式: {type(train_dataset.poi_geo_graph)}")

        print("\n✅ MIMIC3疾病诊断预测数据集测试通过！")
        print("现在可以使用以下命令开始训练:")
        print("  python run.py --dataset MIMIC3 --num_epochs 30 --batch_size 32")

        return True

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_mimic3_dataset()
    if success:
        print("\n🎉 准备开始疾病诊断预测训练！")
    else:
        print("\n❌ 请检查数据文件和配置")
