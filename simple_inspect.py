#!/usr/bin/env python3
"""
简单的数据集查看脚本
"""

import pickle
import os

def inspect_data():
    """查看数据集内容"""

    # NYC数据集
    print("="*60)
    print("NYC 数据集")
    print("="*60)

    # 查看POI坐标
    try:
        with open('/Users/countsheep/Desktop/SIGIR2024_DCHL-main/datasets/NYC/NYC_pois_coos_poi_zero.pkl', 'rb') as f:
            poi_coords = pickle.load(f)
        print(f"POI坐标数据类型: {type(poi_coords)}")
        print(f"POI数量: {len(poi_coords)}")

        print("\n前10个POI坐标:")
        for i, (poi_id, coords) in enumerate(list(poi_coords.items())[:10]):
            print(f"POI {poi_id}: {coords}")

    except Exception as e:
        print(f"加载NYC POI坐标失败: {e}")

    # 查看训练数据
    try:
        with open('/Users/countsheep/Desktop/SIGIR2024_DCHL-main/datasets/NYC/train_poi_zero.txt', 'rb') as f:
            train_data = pickle.load(f)
        print(f"\n训练数据类型: {type(train_data)}")
        print(f"训练数据长度: {len(train_data)}")

        if isinstance(train_data, list) and len(train_data) >= 2:
            sessions_dict = train_data[0]
            labels_dict = train_data[1]

            print(f"\n会话字典长度: {len(sessions_dict)}")
            print(f"标签字典长度: {len(labels_dict)}")

            print("\n前3个用户的会话:")
            for i, (user_id, sessions) in enumerate(list(sessions_dict.items())[:3]):
                print(f"用户 {user_id}: {len(sessions)} 个会话")
                for j, session in enumerate(sessions[:2]):
                    print(f"  会话 {j}: {session}")

            print("\n前5个用户的标签:")
            for i, (user_id, label) in enumerate(list(labels_dict.items())[:5]):
                print(f"用户 {user_id}: 标签 = {label}")

    except Exception as e:
        print(f"加载NYC训练数据失败: {e}")

    # TKY数据集
    print("\n" + "="*60)
    print("TKY 数据集")
    print("="*60)

    # 查看POI坐标
    try:
        with open('/Users/countsheep/Desktop/SIGIR2024_DCHL-main/datasets/TKY/TKY_pois_coos_poi_zero.pkl', 'rb') as f:
            poi_coords = pickle.load(f)
        print(f"POI坐标数据类型: {type(poi_coords)}")
        print(f"POI数量: {len(poi_coords)}")

        print("\n前10个POI坐标:")
        for i, (poi_id, coords) in enumerate(list(poi_coords.items())[:10]):
            print(f"POI {poi_id}: {coords}")

    except Exception as e:
        print(f"加载TKY POI坐标失败: {e}")

if __name__ == "__main__":
    inspect_data()

