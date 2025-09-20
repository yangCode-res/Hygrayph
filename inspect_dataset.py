#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据集查看脚本
用于查看pkl格式的数据集内容
"""

import pickle
import sys
import os
sys.path.append('/Users/countsheep/Desktop/SIGIR2024_DCHL-main')

def load_pickle_file(filepath):
    """加载pickle文件"""
    try:
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        return data
    except Exception as e:
        print(f"加载文件失败 {filepath}: {e}")
        return None

def inspect_sessions_dict(sessions_dict, name="sessions_dict"):
    """查看会话字典"""
    print(f"\n=== {name} 详细信息 ===")
    print(f"类型: {type(sessions_dict)}")
    print(f"长度: {len(sessions_dict)}")

    # 显示前几个用户的会话
    count = 0
    for user_id, sessions in sessions_dict.items():
        if count >= 5:  # 只显示前5个用户
            break
        print(f"用户 {user_id}: {len(sessions)} 个会话")
        for i, session in enumerate(sessions[:3]):  # 每个用户只显示前3个会话
            print(f"  会话 {i}: {session}")
        if len(sessions) > 3:
            print(f"  ... 还有 {len(sessions) - 3} 个会话")
        count += 1

def inspect_labels_dict(labels_dict, name="labels_dict"):
    """查看标签字典"""
    print(f"\n=== {name} 详细信息 ===")
    print(f"类型: {type(labels_dict)}")
    print(f"长度: {len(labels_dict)}")

    # 显示前几个用户的标签
    count = 0
    for user_id, label in labels_dict.items():
        if count >= 10:  # 只显示前10个用户
            break
        print(f"用户 {user_id}: 标签 = {label}")
        count += 1

def inspect_poi_coords(coords_dict, name="poi_coords"):
    """查看POI坐标字典"""
    print(f"\n=== {name} 详细信息 ===")
    print(f"类型: {type(coords_dict)}")
    print(f"POI数量: {len(coords_dict)}")

    # 显示前几个POI的坐标
    count = 0
    for poi_id, coords in coords_dict.items():
        if count >= 10:  # 只显示前10个POI
            break
        print(f"POI {poi_id}: 坐标 = {coords}")
        count += 1

def inspect_train_txt_file(filepath):
    """查看训练数据txt文件"""
    print(f"\n=== 训练数据文件: {os.path.basename(filepath)} ===")
    try:
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        print(f"类型: {type(data)}")
        print(f"长度: {len(data)}")

        # 如果是字典，显示结构
        if isinstance(data, dict):
            print("前5个键值对:")
            count = 0
            for k, v in data.items():
                if count >= 5:
                    break
                print(f"  {k}: {type(v)} - {len(v) if hasattr(v, '__len__') else v}")
                count += 1
        elif isinstance(data, list):
            print("前5个元素:")
            for i, item in enumerate(data[:5]):
                print(f"  [{i}]: {type(item)} - {len(item) if hasattr(item, '__len__') else item}")

    except Exception as e:
        print(f"加载失败: {e}")

def main():
    """主函数"""
    print("=== 数据集查看工具 ===\n")

    # 设置文件路径
    base_path = "/Users/countsheep/Desktop/SIGIR2024_DCHL-main/datasets"

    # 检查NYC数据集
    print("\n" + "="*50)
    print("NYC 数据集")
    print("="*50)

    nyc_train_file = os.path.join(base_path, "NYC/train_poi_zero.txt")
    nyc_coords_file = os.path.join(base_path, "NYC/NYC_pois_coos_poi_zero.pkl")

    # 查看训练数据
    inspect_train_txt_file(nyc_train_file)

    # 查看POI坐标
    coords_data = load_pickle_file(nyc_coords_file)
    if coords_data:
        inspect_poi_coords(coords_data, "NYC POI坐标")

    # 检查TKY数据集
    print("\n" + "="*50)
    print("TKY 数据集")
    print("="*50)

    tky_train_file = os.path.join(base_path, "TKY/train_poi_zero.txt")
    tky_coords_file = os.path.join(base_path, "TKY/TKY_pois_coos_poi_zero.pkl")

    # 查看训练数据
    inspect_train_txt_file(tky_train_file)

    # 查看POI坐标
    coords_data = load_pickle_file(tky_coords_file)
    if coords_data:
        inspect_poi_coords(coords_data, "TKY POI坐标")

    print("\n" + "="*50)
    print("查看完成")
    print("="*50)

if __name__ == "__main__":
    main()

