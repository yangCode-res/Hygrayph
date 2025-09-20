#!/usr/bin/env python3
"""
详细的数据集查看脚本
"""

import pickle

def detailed_inspect():
    """详细查看数据集内容"""

    print("="*80)
    print("NYC 数据集详细内容")
    print("="*80)

    # 加载NYC训练数据
    try:
        with open('/Users/countsheep/Desktop/SIGIR2024_DCHL-main/datasets/NYC/train_poi_zero.txt', 'rb') as f:
            train_data = pickle.load(f)

        sessions_dict = train_data[0]  # 会话字典
        labels_dict = train_data[1]    # 标签字典

        print(f"\n会话数据类型: {type(sessions_dict)}")
        print(f"标签数据类型: {type(labels_dict)}")
        print(f"用户数量: {len(sessions_dict)}")
        print(f"标签数量: {len(labels_dict)}")

        print("\n" + "-"*50)
        print("前3个用户的会话详情:")
        print("-"*50)

        for user_idx in range(min(3, len(sessions_dict))):
            if user_idx in sessions_dict:
                sessions = sessions_dict[user_idx]
                print(f"\n用户 {user_idx}:")
                print(f"  会话数量: {len(sessions)}")
                print(f"  标签: {labels_dict.get(user_idx, 'N/A')}")

                # 显示前2个会话的详细内容
                for session_idx in range(min(2, len(sessions))):
                    session = sessions[session_idx]
                    print(f"  会话 {session_idx}: {session} (长度: {len(session)})")

                # 如果有更多会话，显示统计信息
                if len(sessions) > 2:
                    session_lengths = [len(s) for s in sessions]
                    print(f"  会话长度统计: 平均={sum(session_lengths)/len(session_lengths):.1f}, 最小={min(session_lengths)}, 最大={max(session_lengths)}")

    except Exception as e:
        print(f"加载NYC训练数据失败: {e}")

    print("\n" + "="*80)
    print("TKY 数据集详细内容")
    print("="*80)

    # 加载TKY训练数据
    try:
        with open('/Users/countsheep/Desktop/SIGIR2024_DCHL-main/datasets/TKY/train_poi_zero.txt', 'rb') as f:
            train_data = pickle.load(f)

        sessions_dict = train_data[0]  # 会话字典
        labels_dict = train_data[1]    # 标签字典

        print(f"\n会话数据类型: {type(sessions_dict)}")
        print(f"标签数据类型: {type(labels_dict)}")
        print(f"用户数量: {len(sessions_dict)}")
        print(f"标签数量: {len(labels_dict)}")

        print("\n" + "-"*50)
        print("前3个用户的会话详情:")
        print("-"*50)

        for user_idx in range(min(3, len(sessions_dict))):
            if user_idx in sessions_dict:
                sessions = sessions_dict[user_idx]
                print(f"\n用户 {user_idx}:")
                print(f"  会话数量: {len(sessions)}")
                print(f"  标签: {labels_dict.get(user_idx, 'N/A')}")

                # 显示前2个会话的详细内容
                for session_idx in range(min(2, len(sessions))):
                    session = sessions[session_idx]
                    print(f"  会话 {session_idx}: {session} (长度: {len(session)})")

                # 如果有更多会话，显示统计信息
                if len(sessions) > 2:
                    session_lengths = [len(s) for s in sessions]
                    print(f"  会话长度统计: 平均={sum(session_lengths)/len(session_lengths):.1f}, 最小={min(session_lengths)}, 最大={max(session_lengths)}")

    except Exception as e:
        print(f"加载TKY训练数据失败: {e}")

    # 总结信息
    print("\n" + "="*80)
    print("数据集总结")
    print("="*80)
    print("数据集包含:")
    print("- 会话数据: 用户->多个POI序列的映射")
    print("- 标签数据: 用户->目标POI的映射")
    print("- POI坐标: POI ID->(纬度,经度)的映射")
    print("\n数据特点:")
    print("- NYC: 834个用户, 3835个POI")
    print("- TKY: 2173个用户, 7038个POI")
    print("- 每个用户有多个会话序列")
    print("- 每个会话是一个POI ID序列")
    print("- 标签是用户预测的目标POI")

if __name__ == "__main__":
    detailed_inspect()

