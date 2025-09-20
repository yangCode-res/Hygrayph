
"""
疾病诊断预测数据集示例
使用疾病邻接矩阵替换POI地理邻接矩阵
"""

import torch
from torch.utils.data import DataLoader
from dataset import POIDataset, collate_fn_4sq
import argparse
import pickle
import os

def convert_patient_sequences_to_poi_format(patient_sequences, labels=None):
    """将病人级序列数据转换为POI数据集格式"""
    # 转换sessions_dict格式：{user_id: [sequence]}
    sessions_dict = {}
    labels_dict = {}

    for user_id, sequence in enumerate(patient_sequences):
        # 将单个序列包装成列表格式（模拟多个session）
        sessions_dict[user_id] = [sequence]

        # 生成标签：使用序列中的最后一个疾病作为预测目标
        if labels is None:
            labels_dict[user_id] = sequence[-1] if sequence else 0
        else:
            labels_dict[user_id] = labels[user_id]

    return [sessions_dict, labels_dict]

def create_disease_prediction_dataset():
    """创建用于疾病诊断预测的数据集"""

    # 模拟参数设置
    class Args:
        def __init__(self):
            self.distance_threshold = 8.0  # 对疾病邻接矩阵无效
            self.keep_rate = 0.8
            self.keep_rate_poi = 0.8

    args = Args()

    # 数据文件路径
    patient_data_file = "healthcare/data/mimic3/converted/split/train_patient_sequences.pkl"
    pois_coos_filename = None  # 疾病没有坐标信息
    disease_adj_path = "healthcare/data/mimic3/standard/code_adj.npz"

    # 数据集参数
    num_users = 6000  # 训练集患者数量
    num_pois = 4880   # 疾病数量 (ICD9代码数量)
    padding_idx = 0
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("创建疾病诊断预测数据集...")
    print(f"患者数量: {num_users}")
    print(f"疾病数量: {num_pois}")
    print(f"使用疾病邻接矩阵: {disease_adj_path}")

    # 加载病人级序列数据
    with open(patient_data_file, 'rb') as f:
        patient_sequences = pickle.load(f)

    print(f"加载病人序列数据: {len(patient_sequences)}个序列")

    # 转换为POI数据集格式
    poi_format_data = convert_patient_sequences_to_poi_format(patient_sequences[:num_users])

    # 创建临时文件存储转换后的数据
    temp_data_file = "temp_disease_data.pkl"
    with open(temp_data_file, 'wb') as f:
        pickle.dump(poi_format_data, f)

    print("数据格式转换完成")

    # 创建数据集 - 使用疾病邻接矩阵
    dataset = POIDataset(
        data_filename=temp_data_file,
        pois_coos_filename=pois_coos_filename,
        num_users=num_users,
        num_pois=num_pois,
        padding_idx=padding_idx,
        args=args,
        device=device,
        use_disease_adj=True,           # 启用疾病邻接矩阵模式
        disease_adj_path=disease_adj_path
    )

    # 清理临时文件
    if os.path.exists(temp_data_file):
        os.remove(temp_data_file)
    
    # 创建数据加载器
    batch_size = 32
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_fn_4sq(batch, padding_value=padding_idx)
    )
    
    print(f"批次大小: {batch_size}")
    print(f"批次数量: {len(dataloader)}")
    
    # 获取一个批次的数据
    print("\n获取第一个批次的数据...")
    for batch in dataloader:
        print(f"批次中患者数量: {batch['user_seq'].shape[0]}")
        print(f"序列最大长度: {batch['user_seq'].shape[1]}")
        print(f"标签形状: {batch['label'].shape}")
        print(f"邻接矩阵形状: {dataset.poi_geo_graph.shape}")
        break
    
    return dataset, dataloader

if __name__ == "__main__":
    dataset, dataloader = create_disease_prediction_dataset()
