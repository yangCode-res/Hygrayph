# coding=utf-8
"""
@author: Yantong Lai
@paper: [24 SIGIR] Disentangled Contrastive Hypergraph Learning for Next POI Recommendation

Optimized for MIMIC3 Disease Diagnosis Prediction Task
"""

import argparse
import time
import os
import logging
import yaml
import datetime
import torch.optim as optim
import random

from dataset import *
from model import *
from metrics import batch_performance, multi_label_performance
from utils import *
import numpy as np
import scipy.sparse as sp


class MultiStepLRScheduler:
    """多阶段学习率调度器 - 参考Chet-master实现"""

    def __init__(self, optimizer, epochs, init_lr, milestones, lrs):
        """
        初始化多阶段学习率调度器

        Args:
            optimizer: PyTorch优化器
            epochs: 总训练epoch数
            init_lr: 初始学习率
            milestones: 学习率变化的epoch节点列表
            lrs: 对应milestones的学习率列表
        """
        self.optimizer = optimizer
        self.epochs = epochs
        self.init_lr = init_lr

        # 参数验证
        if not isinstance(milestones, list) or not isinstance(lrs, list):
            raise ValueError("milestones和lrs必须是列表")

        if len(milestones) != len(lrs):
            raise ValueError(f"milestones数量({len(milestones)})必须与lrs数量({len(lrs)})相同")

        if len(milestones) == 0:
            raise ValueError("至少需要一个milestone")

        # 检查milestones是否有效
        if any(m <= 0 or m > epochs for m in milestones):
            raise ValueError(f"milestones值必须在1到{epochs}之间，当前值: {milestones}")

        # 检查milestones是否递增
        if any(milestones[i] >= milestones[i+1] for i in range(len(milestones)-1)):
            raise ValueError(f"milestones必须严格递增，当前值: {milestones}")

        self.lrs = self._generate_lr(milestones, lrs)
        self.current_epoch = 0

    def _generate_lr(self, milestones, lrs):
        """生成每个epoch对应的学习率"""
        milestones = [1] + milestones + [self.epochs + 1]
        lrs = [self.init_lr] + lrs
        lr_grouped = np.concatenate([np.ones((milestones[i + 1] - milestones[i], )) * lrs[i]
                                     for i in range(len(milestones) - 1)])
        return lr_grouped

    def step(self):
        """更新学习率到下一个epoch"""
        lr = self.lrs[self.current_epoch]
        for group in self.optimizer.param_groups:
            group['lr'] = lr
        self.current_epoch += 1

    def reset(self):
        """重置epoch计数器"""
        self.current_epoch = 0

    def get_current_lr(self):
        """获取当前学习率"""
        return self.lrs[self.current_epoch] if self.current_epoch < len(self.lrs) else self.lrs[-1]

# MIMIC3数据集常量
MIMIC3_NUM_USERS = 6000  # 训练集患者数量
MIMIC3_NUM_POIS = 4880   # ICD9疾病代码数量
MIMIC3_PADDING_IDX = 0   # 疾病数据集使用0作为padding
MIMIC3_TEST_USERS = 1000 # 测试集患者数量

# 数据路径常量
MIMIC3_TRAIN_SEQUENCES = "healthcare/data/mimic3/converted/split/train_patient_sequences.pkl"
MIMIC3_TEST_SEQUENCES = "healthcare/data/mimic3/converted/split/test_patient_sequences.pkl"
MIMIC3_TRAIN_LABELS = "healthcare/data/mimic3/standard/train/code_y.npz"
MIMIC3_TEST_LABELS = "healthcare/data/mimic3/standard/test/code_y.npz"
MIMIC3_DISEASE_ADJ = "healthcare/data/mimic3/standard/code_adj.npz"


# clear cache
torch.cuda.empty_cache()
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.enabled = True


# 数据格式转换函数 - 多标签预测任务
def load_multi_label_data(patient_sequences, labels_path):
    """加载多标签数据：输入序列 + 完整的疾病标签向量"""
    sessions_dict = {}
    labels_dict = {}

    # 加载真正的多标签数据
    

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


# parse argument
parser = argparse.ArgumentParser()
parser.add_argument('--dataset', default="MIMIC3", help='MIMIC3 (disease diagnosis prediction)')
parser.add_argument('--seed', default=2025, help='Random seed')
parser.add_argument('--disease_adj_path', type=str, default=MIMIC3_DISEASE_ADJ, help='Path to disease adjacency matrix')
parser.add_argument('--distance_threshold', default=2.5, type=float, help='distance threshold (only for POI datasets)')
parser.add_argument('--keep_rate', type=float, default=1, help='ratio of edges to keep')
parser.add_argument('--keep_rate_poi', type=float, default=1, help='ratio of poi-poi directed edges to keep')
parser.add_argument('--num_epochs', type=int, default=30, help='number of epochs')
parser.add_argument('--batch_size', type=int, default=200, help='input batch size')
parser.add_argument('--emb_dim', type=int, default=150, help='embedding size')
parser.add_argument('--lr', type=float, default=1e-2, help='learning rate')
parser.add_argument('--decay', type=float, default=5e-4)    # 5e-4
parser.add_argument('--dropout', type=float, default=0.3, help='dropout')    # 0.3
parser.add_argument('--deviceID', type=int, default=0)
parser.add_argument('--lambda_cl', type=float, default=0.1, help='lambda of contrastive loss')
parser.add_argument('--lr_scheduler_type', type=str, default='multistep', choices=['multistep', 'plateau'],
                    help='learning rate scheduler type')

parser.add_argument('--lr_milestones', type=str, default='5,10,15',
                    help='learning rate change milestones (comma-separated)')
parser.add_argument('--lr_values', type=str, default='5e-4,1e-4,5e-5',
                    help='learning rates corresponding to milestones (comma-separated)')
parser.add_argument('--num_mv_layers', type=int, default=4)
parser.add_argument('--num_geo_layers', type=int, default=3)
parser.add_argument('--num_di_layers', type=int, default=3, help='layer number of directed hypergraph convolutional network')
parser.add_argument('--temperature', type=float, default=0.1)
parser.add_argument('--lr_scheduler_factor', type=float, default=0.1, help='Learning rate scheduler factor')
parser.add_argument('--save_dir', type=str, default="logs")
args = parser.parse_args()

# set random seed
random.seed(args.seed)
np.random.seed(args.seed)

torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)

# set device gpu/cpu
device = torch.device("cuda:{}".format(args.deviceID) if torch.cuda.is_available() else "cpu")

# set save_dir
current_time = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
if not os.path.exists(args.save_dir):
    os.mkdir(args.save_dir)
current_save_dir = os.path.join(args.save_dir, current_time)

# create current save_dir
os.mkdir(current_save_dir)

# Setup logger
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    filename=os.path.join(current_save_dir, f"log_training.txt"),
                    filemode='w+')
console = logging.StreamHandler()
console.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
console.setFormatter(formatter)
logging.getLogger('').addHandler(console)
logging.getLogger('matplotlib.font_manager').disabled = True

# Save run settings
args_filename = args.dataset + '_args.yaml'
with open(os.path.join(current_save_dir, args_filename), 'w') as f:
    # 只保存基本参数，避免不可序列化的对象
    args_dict = {
        'dataset': args.dataset,
        'seed': args.seed,
        'disease_adj_path': args.disease_adj_path,
        'distance_threshold': args.distance_threshold,
        'keep_rate': args.keep_rate,
        'keep_rate_poi': args.keep_rate_poi,
        'num_epochs': args.num_epochs,
        'batch_size': args.batch_size,
        'emb_dim': args.emb_dim,
        'lr': args.lr,
        'decay': args.decay,
        'dropout': args.dropout,
        'deviceID': args.deviceID,
        'lambda_cl': args.lambda_cl,
        'lr_scheduler_type': args.lr_scheduler_type,
        'lr_milestones': args.lr_milestones,
        'lr_values': args.lr_values,
        'num_mv_layers': args.num_mv_layers,
        'num_geo_layers': args.num_geo_layers,
        'num_di_layers': args.num_di_layers,
        'temperature': args.temperature,
        'lr_scheduler_factor': args.lr_scheduler_factor,
        'save_dir': args.save_dir
    }
    yaml.dump(args_dict, f, sort_keys=False)


def main():
    # Parse Arguments
    logging.info("1. Parse Arguments")
    logging.info("Dataset: {}, Batch size: {}, Epochs: {}".format(args.dataset, args.batch_size, args.num_epochs))
    logging.info("device: {}".format(device))

    # MIMIC3疾病诊断预测参数
    NUM_USERS = MIMIC3_NUM_USERS
    NUM_POIS = MIMIC3_NUM_POIS
    PADDING_IDX = MIMIC3_PADDING_IDX

    # Load Dataset
    logging.info("2. Load Dataset")

    # MIMIC3疾病诊断预测数据集
    import pickle
    import os

    def create_mimic3_dataset(data_path, labels_path, num_users, dataset_name):
        """创建MIMIC3数据集"""
        logging.info(f"正在加载和转换MIMIC3{dataset_name}数据...")

        with open(data_path, 'rb') as f:
            sequences = pickle.load(f)

        # 加载多标签数据
        poi_data = load_multi_label_data(sequences[:num_users], labels_path)

        # 创建临时文件
        temp_file = f"temp_{dataset_name.lower()}_data_{args.dataset}.pkl"
        with open(temp_file, 'wb') as f:
            pickle.dump(poi_data, f)

        dataset = POIDataset(
            data_filename=temp_file,
            pois_coos_filename=None,  # 疾病没有坐标信息
            num_users=num_users,
            num_pois=NUM_POIS,
            padding_idx=PADDING_IDX,
            args=args,
            device=device,
            use_disease_adj=True,  # 使用疾病邻接矩阵
            disease_adj_path=args.disease_adj_path
        )

        # 清理临时文件
        if os.path.exists(temp_file):
            os.remove(temp_file)

        return dataset

    # 创建训练和测试数据集
    train_dataset = create_mimic3_dataset(
        MIMIC3_TRAIN_SEQUENCES,
        MIMIC3_TRAIN_LABELS,
        NUM_USERS,
        "训练"
    )

    test_dataset = create_mimic3_dataset(
        MIMIC3_TEST_SEQUENCES,
        MIMIC3_TEST_LABELS,
        MIMIC3_TEST_USERS,
        "测试"
    )

    # 3. Construct DataLoader
    logging.info("3. Construct DataLoader")
    train_dataloader = DataLoader(dataset=train_dataset, batch_size=args.batch_size, shuffle=True,
                                  collate_fn=lambda batch: collate_fn_4sq(batch, padding_value=PADDING_IDX))
    test_dataloader = DataLoader(dataset=test_dataset, batch_size=args.batch_size, shuffle=True,
                                 collate_fn=lambda batch: collate_fn_4sq(batch, padding_value=PADDING_IDX))

    # Load Model
    logging.info("4. Load Model")
    model = DCHL(NUM_USERS, NUM_POIS, args, device)
    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.decay)
    # 多标签预测任务使用BCEWithLogitsLoss
    criterion = nn.BCEWithLogitsLoss().to(device)
    logging.info("使用多标签损失函数: BCEWithLogitsLoss")

    # 创建学习率调度器
    actual_scheduler_type = 'plateau'  # 默认使用plateau

    if args.lr_scheduler_type == 'multistep':
        # 解析milestones和对应的学习率
        try:
            milestones = [int(x.strip()) for x in args.lr_milestones.split(',')]
            lr_values = [float(x.strip()) for x in args.lr_values.split(',')]

            # 参数验证
            if len(milestones) != len(lr_values):
                raise ValueError(f"milestones数量({len(milestones)})必须与lr_values数量({len(lr_values)})相同")

            if len(milestones) == 0:
                raise ValueError("至少需要一个milestone")

            # 检查milestones是否有效
            if any(m <= 0 or m > args.num_epochs for m in milestones):
                raise ValueError(f"milestones值必须在1到{args.num_epochs}之间，当前值: {milestones}")

            # 检查milestones是否递增
            if any(milestones[i] >= milestones[i+1] for i in range(len(milestones)-1)):
                raise ValueError(f"milestones必须严格递增，当前值: {milestones}")

            lr_scheduler = MultiStepLRScheduler(
                optimizer=optimizer,
                epochs=args.num_epochs,
                init_lr=args.lr,
                milestones=milestones,
                lrs=lr_values
            )
            actual_scheduler_type = 'multistep'
            logging.info(f"使用MultiStepLRScheduler: milestones={milestones}, lrs={lr_values}")
        except Exception as e:
            logging.error(f"MultiStepLRScheduler参数错误: {e}")
            logging.info("回退到ReduceLROnPlateau调度器")
            lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, 'min', verbose=True, factor=args.lr_scheduler_factor)
            actual_scheduler_type = 'plateau'
            logging.info(f"使用ReduceLROnPlateau调度器: factor={args.lr_scheduler_factor}")
    else:
        # 保留原有的ReduceLROnPlateau调度器
        lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 'min', verbose=True, factor=args.lr_scheduler_factor)
        actual_scheduler_type = 'plateau'
        logging.info(f"使用ReduceLROnPlateau调度器: factor={args.lr_scheduler_factor}")

    # Train
    logging.info("5. Start Training")

    # 多标签任务的评估指标
    final_results = {
        "AUC": 0.0,
        "F1_macro": 0.0,
        "F1_weighted": 0.0,  # w-f1
        "Precision_macro": 0.0,
        "Recall_macro": 0.0,
        "Recall_at_10": 0.0,  # R@10
        "Recall_at_20": 0.0   # R@20
    }
    logging.info("多标签疾病预测任务 - 评估指标: AUC, F1, w-F1, Precision, Recall, R@10, R@20")

    monitor_loss = float('inf')
    best_test_rec5 = 0.0
    for epoch in range(args.num_epochs):
        logging.info("================= Epoch {}/{} =================".format(epoch, args.num_epochs))
        start_time = time.time()
        model.train()

        train_loss = 0.0

        # to save results (多标签任务的评估数组)
        train_auc_array = np.zeros(len(train_dataloader))
        train_f1_array = np.zeros(len(train_dataloader))
        train_f1_weighted_array = np.zeros(len(train_dataloader))  # w-f1
        train_precision_array = np.zeros(len(train_dataloader))   # precision
        train_recall_array = np.zeros(len(train_dataloader))      # recall
        train_r10_array = np.zeros(len(train_dataloader))  # R@10
        train_r20_array = np.zeros(len(train_dataloader))  # R@20
        for idx, batch in enumerate(train_dataloader):
            optimizer.zero_grad()

            predictions, loss_cl_users, loss_cl_pois = model(train_dataset, batch)
            # print("this is predictions",predictions.shape)[batch_size,4880]
            # calculate loss
            loss_rec = criterion(predictions, batch["label"].to(device))
            loss = loss_rec + args.lambda_cl * (loss_cl_pois + loss_cl_users)
            print("\r[Epoch {}] Train. Batch {}/{} | loss_rec: {:.4f}; loss_cl_pois: {:.4f}; loss_cl_users: {:.4f}; loss: {:.4f}".format(
                epoch, idx+1, len(train_dataloader), loss_rec.item(), loss_cl_pois, loss_cl_users, loss), end='', flush=True)

            loss.backward()
            optimizer.step()
            train_loss += loss.item()

            # 多标签任务评估
            multi_results = multi_label_performance(predictions.detach().cpu(), batch["label"].detach().cpu())
            # print("this is labels",batch["label"].detach().cpu().shape) [batch_sizie,4880]
            # 累积到训练数组中
            train_auc_array[idx] = multi_results['auc']
            train_f1_array[idx] = multi_results['f1_macro']
            train_f1_weighted_array[idx] = multi_results['f1_weighted']  # w-f1
            train_precision_array[idx] = multi_results['precision_macro']  # precision
            train_recall_array[idx] = multi_results['recall_macro']  # recall
            train_r10_array[idx] = multi_results['recall_at_10']  # R@10
            train_r20_array[idx] = multi_results['recall_at_20']  # R@20


        logging.info("Training finishes at this epoch. It takes {} min".format((time.time() - start_time) / 60))
        print()  # 换行，为测试阶段做准备
        logging.info("Training loss: {:.4f}".format(train_loss / len(train_dataloader)))
        logging.info("Training Epoch {}/{} results:".format(epoch, args.num_epochs))

        logging.info("AUC: {:.4f}".format(np.mean(train_auc_array)))
        logging.info("F1_macro: {:.4f}".format(np.mean(train_f1_array)))
        logging.info("F1_weighted: {:.4f}".format(np.mean(train_f1_weighted_array)))  # w-f1
        logging.info("R@10: {:.4f}".format(np.mean(train_r10_array)))  # R@10
        logging.info("R@20: {:.4f}".format(np.mean(train_r20_array)))  # R@20
        logging.info("\n")

        logging.info("Testing")
        test_loss = 0.0

        test_auc_array = np.zeros(len(test_dataloader))
        test_f1_array = np.zeros(len(test_dataloader))
        test_f1_weighted_array = np.zeros(len(test_dataloader))  # w-f1
        test_precision_array = np.zeros(len(test_dataloader))   # precision
        test_recall_array = np.zeros(len(test_dataloader))      # recall
        test_r10_array = np.zeros(len(test_dataloader))  # R@10
        test_r20_array = np.zeros(len(test_dataloader))  # R@20

        model.eval()
        with torch.no_grad():
            for idx, batch in enumerate(test_dataloader):

                predictions, loss_cl_users, loss_cl_pois = model(test_dataset, batch)

                # calculate loss
                loss_rec = criterion(predictions, batch["label"].to(device))
                loss = loss_rec + args.lambda_cl * (loss_cl_pois + loss_cl_users)
                print("\r[Epoch {}] Test. Batch {}/{} | loss_rec: {:.4f}; loss_cl_pois: {:.4f}; loss_cl_users: {:.4f}; loss: {:.4f}".format(
                    epoch, idx+1, len(test_dataloader), loss_rec.item(), loss_cl_pois, loss_cl_users, loss), end='', flush=True)

                test_loss += loss.item()

                # 多标签任务评估
                multi_results = multi_label_performance(predictions.detach().cpu(), batch["label"].detach().cpu())
                test_auc_array[idx] = multi_results['auc']
                test_f1_array[idx] = multi_results['f1_macro']
                test_f1_weighted_array[idx] = multi_results['f1_weighted']  # w-f1
                test_precision_array[idx] = multi_results['precision_macro']  # precision
                test_recall_array[idx] = multi_results['recall_macro']  # recall
                test_r10_array[idx] = multi_results['recall_at_10']  # R@10
                test_r20_array[idx] = multi_results['recall_at_20']  # R@20

        logging.info("Testing finishes")
        print()  # 换行，为下一轮epoch做准备
        logging.info("Testing loss: {}".format(test_loss / len(test_dataloader)))
        logging.info("Testing results:")

        auc = np.mean(test_auc_array)
        f1 = np.mean(test_f1_array)
        f1_weighted = np.mean(test_f1_weighted_array)  # w-f1
        r10 = np.mean(test_r10_array)  # R@10
        r20 = np.mean(test_r20_array)  # R@20
        logging.info("AUC: {:.4f}".format(auc))
        logging.info("F1_macro: {:.4f}".format(f1))
        logging.info("F1_weighted: {:.4f}".format(f1_weighted))  # w-f1
        logging.info("R@10: {:.4f}".format(r10))  # R@10
        logging.info("R@20: {:.4f}".format(r20))  # R@20

        # Check monitor loss and monitor score for updating
        monitor_loss = min(monitor_loss, test_loss)

        # Learning rate scheduler
        if actual_scheduler_type == 'multistep':
            lr_scheduler.step()
            current_lr = lr_scheduler.get_current_lr()
            logging.info(f"Epoch {epoch} 学习率更新为: {current_lr}")
        else:
            lr_scheduler.step(monitor_loss)

        # 多标签任务：使用AUC作为主要指标
        test_auc = np.mean(test_auc_array)
        if test_auc > best_test_rec5:  # 复用变量名
            best_test_rec5 = test_auc
            logging.info("Update test results and save model at epoch{} (AUC: {:.4f})".format(epoch, test_auc))

            # define saved_model_path
            saved_model_path = os.path.join(current_save_dir, "{}.pt".format(args.dataset))
            torch.save(model.state_dict(), saved_model_path)

        # update best result
        final_results["AUC"] = max(final_results["AUC"], test_auc)
        final_results["F1_macro"] = max(final_results["F1_macro"], np.mean(test_f1_array))
        final_results["F1_weighted"] = max(final_results["F1_weighted"], np.mean(test_f1_weighted_array))  # w-f1
        final_results["Recall_at_10"] = max(final_results["Recall_at_10"], np.mean(test_r10_array))  # R@10
        final_results["Recall_at_20"] = max(final_results["Recall_at_20"], np.mean(test_r20_array))  # R@20
        final_results["Precision_macro"] = max(final_results["Precision_macro"], np.mean(test_precision_array))
        final_results["Recall_macro"] = max(final_results["Recall_macro"], np.mean(test_recall_array))
        logging.info("==================================\n\n")

    logging.info("6. Final Results")
    formatted_dict = {key: f"{value:.4f}" for key, value in final_results.items()}
    logging.info(formatted_dict)
    logging.info("\n")


# 快速测试函数
def quick_test():
    """快速测试MIMIC3数据集加载是否正常"""

    # 设置测试参数
    test_args = type('Args', (), {})()
    test_args.dataset = "MIMIC3"
    test_args.disease_adj_path = MIMIC3_DISEASE_ADJ
    test_args.batch_size = 4  # 小批量用于测试
    test_args.distance_threshold = 2.5
    test_args.keep_rate = 1.0
    test_args.keep_rate_poi = 1.0
    test_args.use_disease_adj = True

    print("=== 快速测试MIMIC3疾病诊断预测数据集 ===")

    # MIMIC3数据集参数
    NUM_USERS = MIMIC3_NUM_USERS
    NUM_POIS = MIMIC3_NUM_POIS
    PADDING_IDX = MIMIC3_PADDING_IDX
    print(f"✓ 数据集参数: NUM_USERS={NUM_USERS}, NUM_POIS={NUM_POIS}, PADDING_IDX={PADDING_IDX}")

    # 测试数据集创建
    try:
        from dataset import POIDataset
        import pickle

        # 加载并转换数据
        with open(MIMIC3_TRAIN_SEQUENCES, 'rb') as f:
            test_sequences = pickle.load(f)

        # 加载多标签数据
        test_poi_data = load_multi_label_data(test_sequences[:10], MIMIC3_TRAIN_LABELS)

        # 创建临时文件
        temp_test_file = "temp_quick_test_data.pkl"
        with open(temp_test_file, 'wb') as f:
            pickle.dump(test_poi_data, f)

        test_dataset = POIDataset(
            data_filename=temp_test_file,
            pois_coos_filename=None,
            num_users=10,  # 只测试前10个样本
            num_pois=NUM_POIS,
            padding_idx=PADDING_IDX,
            args=test_args,
            device=torch.device('cpu'),  # 使用CPU测试
            use_disease_adj=True,
            disease_adj_path=test_args.disease_adj_path
        )
        print("✓ 数据集创建成功")

        # 测试数据加载器
        from torch.utils.data import DataLoader
        from dataset import collate_fn_4sq

        test_loader = DataLoader(
            test_dataset,
            batch_size=test_args.batch_size,
            shuffle=False,
            collate_fn=lambda batch: collate_fn_4sq(batch, padding_value=PADDING_IDX)
        )

        # 测试获取一个批次
        for batch in test_loader:
            print(f"✓ 数据加载器测试成功: 批次大小={len(batch['user_seq'])}, 序列长度={batch['user_seq'].shape[1]}")
            break

        # 清理临时文件
        if os.path.exists(temp_test_file):
            os.remove(temp_test_file)

        print("✅ 所有测试通过！可以开始正式训练。")

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        return False

    return True

if __name__ == '__main__':
    main()

