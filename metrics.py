# coding=utf-8
"""
@author: Yantong Lai
@paper: [24 SIGIR] Disentangled Contrastive Hypergraph Learning for Next POI Recommendation
"""

import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

def hit_k(y_pred, y_true, k):
    y_pred_indices = y_pred.topk(k=k).indices.tolist()
    if y_true in y_pred_indices:
        return 1
    else:
        return 0


def ndcg_k(y_pred, y_true, k):
    y_pred_indices = y_pred.topk(k=k).indices.tolist()
    if y_true in y_pred_indices:
        position = y_pred_indices.index(y_true) + 1
        return 1 / np.log2(1 + position)
    else:
        return 0


def mAP_metric(y_true_seq, y_pred_seq, k):
    # AP: area under PR curve
    # But in next POI rec, the number of positive sample is always 1. Precision is not well defined.
    # Take def of mAP from Personalized Long- and Short-term Preference Learning for Next POI Recommendation
    rlt = 0
    for y_true, y_pred in zip(y_true_seq, y_pred_seq):
        rec_list = y_pred.argsort()[-k:][::-1]
        r_idx = np.where(rec_list == y_true)[0]
        if len(r_idx) != 0:
            rlt += 1 / (r_idx[0] + 1)
    return rlt / len(y_true_seq)


def MRR_metric(y_true_seq, y_pred_seq):
    """Mean Reciprocal Rank: Reciprocal of the rank of the first relevant item """
    rlt = 0
    for y_true, y_pred in zip(y_true_seq, y_pred_seq):
        rec_list = y_pred.argsort()[-len(y_pred):][::-1]
        r_idx = np.where(rec_list == y_true)[0][0]
        rlt += 1 / (r_idx + 1)
    return rlt / len(y_true_seq)


def batch_performance(batch_y_pred, batch_y_true, k):
    """单标签推荐任务的评估 (POI推荐)"""
    batch_size = batch_y_pred.size(0)
    batch_recall = 0
    batch_ndcg = 0
    for idx in range(batch_size):
        hit = hit_k(batch_y_pred[idx], batch_y_true[idx], k)
        batch_recall += hit
        ndcg = ndcg_k(batch_y_pred[idx], batch_y_true[idx], k)
        batch_ndcg += ndcg

    recall = batch_recall / batch_size
    ndcg = batch_ndcg / batch_size

    return recall, ndcg
def f1_evalute(y_true_hot, y_pred, metrics='weighted'):
    result = np.zeros_like(y_true_hot)
    for i in range(len(result)):
        true_number = np.sum(y_true_hot[i] == 1)
        result[i][y_pred[i][:true_number]] = 1
    return f1_score(y_true=y_true_hot, y_pred=result, average=metrics, zero_division=0)

def multi_label_performance(batch_y_pred, batch_y_true):
    """多标签分类任务的评估 (疾病预测)"""

    # 将预测概率转换为二进制预测 (阈值=0.5)
    batch_y_pred_binary = (batch_y_pred.sigmoid() > 0.5).cpu().numpy()
    batch_y_true_np = batch_y_true.cpu().numpy()

    batch_size = batch_y_pred.size(0)

    # 计算各项指标
    auc_scores = []
    f1_scores = []
    precision_scores = []
    recall_scores = []
    recall_at_10_scores = []  # R@10
    recall_at_20_scores = []  # R@20

    # 计算基于top-K的加权F1 (参考Chet-master实现) - 批量计算
    if batch_size > 0:
        # 获取所有样本的预测概率排序索引
        pred_indices_batch = []
        for idx in range(batch_size):
            y_pred_probs = batch_y_pred[idx].cpu().numpy()
            pred_indices = np.argsort(y_pred_probs)[::-1]  # 按概率降序排序
            pred_indices_batch.append(pred_indices)

        pred_indices_batch = np.array(pred_indices_batch)

        # 使用批量版本的f1计算
        f1_weighted_batch = f1_batch(batch_y_true_np, pred_indices_batch, metrics='weighted')
    else:
        f1_weighted_batch = 0.0

    for idx in range(batch_size):
        y_pred_probs = batch_y_pred[idx].cpu().numpy()  # 预测概率
        y_true = batch_y_true_np[idx]
        y_pred_binary = batch_y_pred_binary[idx]

        # 计算AUC (需要至少一个正样本和一个负样本)
        if np.sum(y_true) > 0 and np.sum(y_true) < len(y_true):
            try:
                auc = roc_auc_score(y_true, y_pred_probs)
                auc_scores.append(auc)
            except:
                pass

        # 计算F1, Precision, Recall (基于阈值)
        if np.sum(y_true) > 0:  # 确保有正样本
            f1 = f1_score(y_true, y_pred_binary, average='macro', zero_division=0)
            precision = precision_score(y_true, y_pred_binary, average='macro', zero_division=0)
            recall = recall_score(y_true, y_pred_binary, average='macro', zero_division=0)

            f1_scores.append(f1)
            precision_scores.append(precision)
            recall_scores.append(recall)

            # 计算R@10和R@20
            recall_at_10, recall_at_20 = calculate_recall_at_k(y_pred_probs, y_true, k_values=[10, 20])
            recall_at_10_scores.append(recall_at_10)
            recall_at_20_scores.append(recall_at_20)

    # 计算平均值
    results = {
        'auc': np.mean(auc_scores) if auc_scores else 0.0,
        'f1_macro': np.mean(f1_scores) if f1_scores else 0.0,
        'f1_weighted': f1_weighted_batch,  # 基于top-K的w-f1 - 批量计算结果
        'precision_macro': np.mean(precision_scores) if precision_scores else 0.0,
        'recall_macro': np.mean(recall_scores) if recall_scores else 0.0,
        'recall_at_10': np.mean(recall_at_10_scores) if recall_at_10_scores else 0.0,  # R@10
        'recall_at_20': np.mean(recall_at_20_scores) if recall_at_20_scores else 0.0,  # R@20
        'num_samples_with_auc': len(auc_scores),
        'num_samples_with_f1': len(f1_scores)
    }

    return results


def f1_batch(y_true_hot, y_pred_indices, metrics='weighted'):
    """批量计算加权F1分数 (直接参考Chet-master实现)"""
    from sklearn.metrics import f1_score

    result = np.zeros_like(y_true_hot)
    for i in range(len(result)):
        true_number = np.sum(y_true_hot[i] == 1)
        if true_number > 0:
            result[i][y_pred_indices[i][:true_number]] = 1

    return f1_score(y_true=y_true_hot, y_pred=result, average=metrics, zero_division=0)


def calculate_weighted_f1_topk(y_pred_probs, y_true, metrics='weighted'):
    """基于top-K预测计算加权F1分数 (参考Chet-master实现)"""
    from sklearn.metrics import f1_score

    # 获取预测概率最高的索引 (降序排列) - 这是关键步骤
    pred_indices = np.argsort(y_pred_probs)[::-1]

    # 计算真实标签的数量
    true_number = np.sum(y_true == 1)

    if true_number == 0:
        return 0.0

    # 创建top-K预测结果 - 与Chet-master逻辑完全一致
    result = np.zeros_like(y_true)
    result[pred_indices[:true_number]] = 1

    # 计算加权F1分数 - 使用与Chet-master相同的参数顺序
    return f1_score(y_true=y_true, y_pred=result, average=metrics, zero_division=0)


def calculate_recall_at_k(y_pred_probs, y_true, k_values=[10, 20]):
    """计算top-k预测中的召回率"""
    # 获取预测概率最高的k个索引
    top_k_indices_10 = np.argsort(y_pred_probs)[-k_values[0]:][::-1]
    top_k_indices_20 = np.argsort(y_pred_probs)[-k_values[1]:][::-1]

    # 创建top-k预测的二进制向量
    y_pred_top_10 = np.zeros_like(y_true)
    y_pred_top_20 = np.zeros_like(y_true)

    y_pred_top_10[top_k_indices_10] = 1
    y_pred_top_20[top_k_indices_20] = 1

    # 计算召回率
    if np.sum(y_true) > 0:
        recall_at_10 = np.sum(y_pred_top_10 * y_true) / np.sum(y_true)
        recall_at_20 = np.sum(y_pred_top_20 * y_true) / np.sum(y_true)
    else:
        recall_at_10 = 0.0
        recall_at_20 = 0.0

    return recall_at_10, recall_at_20


def top_k_prec_recall(y_true_hot, y_pred_probs, ks=[10, 20]):
    """计算top-k的精确率和召回率 (参考Chet-master实现)"""
    precisions = np.zeros((len(ks),))
    recalls = np.zeros((len(ks),))

    for pred_probs, true_hot in zip(y_pred_probs, y_true_hot):
        true = np.where(true_hot == 1)[0].tolist()
        true_set = set(true)

        # 获取预测概率最高的索引
        pred_indices = np.argsort(pred_probs)[::-1]  # 降序排序

        for i, k in enumerate(ks):
            # top-k预测
            pred_top_k = set(pred_indices[:k])
            intersection = pred_top_k.intersection(true_set)

            # 计算精确率和召回率
            if k > 0:
                precision = len(intersection) / k
            else:
                precision = 0.0

            if len(true_set) > 0:
                recall = len(intersection) / len(true_set)
            else:
                recall = 0.0

            precisions[i] += precision
            recalls[i] += recall

    # 计算平均值
    num_samples = len(y_true_hot)
    precisions = precisions / num_samples
    recalls = recalls / num_samples

    return precisions, recalls


