"""
Fashion-MNIST 实时训练可视化脚本

功能说明：
- 自动下载 Fashion-MNIST 数据集（10类服装，28×28灰度图）
- 使用 SimpleCNN 模型进行训练（约20万参数）
- 实时可视化：损失曲线、准确率曲线、预测样本网格、混淆矩阵
- 训练完成后保存最佳模型并打印详细指标

依赖：pip install torch torchvision matplotlib

运行：python train_vis.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import ToTensor
import numpy as np
from collections import defaultdict
import sys
import os

# 默认使用非交互式后端（最安全）
GUI_AVAILABLE = False
import matplotlib
matplotlib.use('Agg')  # 先设置为非交互式后端
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# 配置中文字体支持（即使在非 GUI 模式下也配置，用于保存图片）
font_names = [
    'Microsoft YaHei',    # 微软雅黑（推荐）
    'SimHei',              # 黑体
    'KaiTi',               # 楷体
    'FangSong',            # 仿宋
    'SimSun',              # 宋体
    'NSimSun',             # 新宋体
    'PMingLiU',            # 细明体
    'MingLiU',             # 细明体
    'DFKai-SB',            # 标楷体
    'Arial Unicode MS',    # Arial  Unicode
]
matplotlib.rcParams['font.family'] = ['sans-serif']
matplotlib.rcParams['font.sans-serif'] = font_names
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 尝试检测是否可以使用 GUI 模式
# 注意：在某些环境下，即使 TkAgg 可用，创建窗口也可能导致崩溃
# 所以默认不启用 GUI 模式，除非用户明确设置环境变量
if os.environ.get('ENABLE_GUI', '0') == '1':
    try:
        # 尝试切换到 TkAgg 后端
        matplotlib.use('TkAgg', force=True)
        # 测试是否可以创建窗口
        import tkinter as tk
        root = tk.Tk()
        root.destroy()
        GUI_AVAILABLE = True
        print("已启用 GUI 模式（通过 ENABLE_GUI=1 环境变量）")
    except Exception as e:
        print(f"警告: 无法启用 GUI 模式，将继续使用无 GUI 模式: {e}")
        GUI_AVAILABLE = False
        # 切换回 Agg 后端
        matplotlib.use('Agg', force=True)
else:
    print("使用无 GUI 模式（设置 ENABLE_GUI=1 可启用实时可视化）")


# ==================== 指标计算函数（不依赖 sklearn）====================

def calculate_metrics(y_true, y_pred, num_classes=10):
    """
    计算各类别的 Precision, Recall, F1-score
    
    参数：
    - y_true: 真实标签列表/数组
    - y_pred: 预测标签列表/数组
    - num_classes: 类别数
    
    返回：
    - precision: 各类别的精确率
    - recall: 各类别的召回率
    - f1: 各类别的 F1 值
    - support: 各类别的样本数
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    
    precision = np.zeros(num_classes, dtype=np.float64)
    recall = np.zeros(num_classes, dtype=np.float64)
    f1 = np.zeros(num_classes, dtype=np.float64)
    support = np.zeros(num_classes, dtype=np.int64)
    
    for cls in range(num_classes):
        # True Positives: 预测为cls，真实也为cls
        tp = np.sum((y_true == cls) & (y_pred == cls))
        # False Positives: 预测为cls，真实不是cls
        fp = np.sum((y_true != cls) & (y_pred == cls))
        # False Negatives: 预测不是cls，真实是cls
        fn = np.sum((y_true == cls) & (y_pred != cls))
        # Support: 真实为cls的总数
        support[cls] = np.sum(y_true == cls)
        
        # 计算 Precision (避免除零)
        if tp + fp > 0:
            precision[cls] = tp / (tp + fp)
        else:
            precision[cls] = 0.0
            
        # 计算 Recall (避免除零)
        if tp + fn > 0:
            recall[cls] = tp / (tp + fn)
        else:
            recall[cls] = 0.0
            
        # 计算 F1-score (避免除零)
        if precision[cls] + recall[cls] > 0:
            f1[cls] = 2 * (precision[cls] * recall[cls]) / (precision[cls] + recall[cls])
        else:
            f1[cls] = 0.0
            
    return precision, recall, f1, support


def calculate_macro_metrics(precision, recall, f1):
    """计算宏平均（各类别平均）"""
    macro_prec = np.mean(precision)
    macro_rec = np.mean(recall)
    macro_f1 = np.mean(f1)
    return macro_prec, macro_rec, macro_f1


def calculate_micro_metrics(y_true, y_pred, num_classes=10):
    """
    计算微平均（整体统计所有类别
    
    微平均：将所有类别的 TP, FP, FN 加总后再计算
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    
    total_tp = 0
    total_fp = 0
    total_fn = 0
    
    for cls in range(num_classes):
        tp = np.sum((y_true == cls) & (y_pred == cls))
        fp = np.sum((y_true != cls) & (y_pred == cls))
        fn = np.sum((y_true == cls) & (y_pred != cls))
        total_tp += tp
        total_fp += fp
        total_fn += fn
    
    # 微平均 Precision
    if total_tp + total_fp > 0:
        micro_prec = total_tp / (total_tp + total_fp)
    else:
        micro_prec = 0.0
        
    # 微平均 Recall
    if total_tp + total_fn > 0:
        micro_rec = total_tp / (total_tp + total_fn)
    else:
        micro_rec = 0.0
        
    # 微平均 F1
    if micro_prec + micro_rec > 0:
        micro_f1 = 2 * (micro_prec * micro_rec) / (micro_prec + micro_rec)
    else:
        micro_f1 = 0.0
        
    return micro_prec, micro_rec, micro_f1


# ==================== 模型类定义 ====================

class SimpleCNN(nn.Module):
    """
    简单的 CNN 模型，用于 Fashion-MNIST 分类
    
    网络结构：
    1. Conv2d(1, 32, 3) + ReLU + MaxPool2d(2)
       - 输入: 1×28×28，输出: 32×13×13
    2. Conv2d(32, 64, 3) + ReLU + MaxPool2d(2)
       - 输入: 32×13×13，输出: 64×5×5
    3. Flatten: 64×5×5 = 1600 特征
    4. Linear(1600, 128) + ReLU + Dropout(0.5)
    5. Linear(128, 10) - 10分类输出
    
    参数量：约 20万
    """
    
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # 第一层卷积：1通道输入，32通道输出，3×3卷积核
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3)
        # 第二层卷积：32通道输入，64通道输出，3×3卷积核
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        # 全连接层：64×5×5 = 1600 个特征
        self.fc1 = nn.Linear(1600, 128)
        # 输出层：128 → 10
        self.fc2 = nn.Linear(128, 10)
        
        # 池化层：2×2 最大池化
        self.pool = nn.MaxPool2d(2)
        # 激活函数
        self.relu = nn.ReLU()
        # Dropout 层，防止过拟合
        self.dropout = nn.Dropout(0.5)
        # Flatten 层
        self.flatten = nn.Flatten()
        
    def forward(self, x):
        # 第一层：Conv + ReLU + Pool
        x = self.pool(self.relu(self.conv1(x)))
        # 第二层：Conv + ReLU + Pool
        x = self.pool(self.relu(self.conv2(x)))
        # Flatten
        x = self.flatten(x)
        # 全连接层 + ReLU + Dropout
        x = self.dropout(self.relu(self.fc1(x)))
        # 输出层
        x = self.fc2(x)
        return x


# ==================== 可视化类定义 ====================

class Visualizer:
    """
    实时可视化类，使用 matplotlib 创建 4 个子图：
    
    1. 左上 - 损失曲线（训练损失 + 验证损失）
       - 每 100 个 batch 更新一次
       - 蓝线：训练损失（实时延伸）
       - 橙线（点）：验证损失（每 epoch 更新）
    
    2. 右上 - 准确率曲线（训练准确率 + 验证准确率）
       - 每 epoch 更新一次
       - 绿线：训练准确率
       - 红线：验证准确率
       - 带数据点标记
    
    3. 左下 - 预测样本网格（3×3）
       - 每 200 个 batch 更新一次
       - 从测试集随机取 9 张图
       - 显示预测/真实标签，预测正确绿色，错误红色
    
    4. 右下 - 混淆矩阵热力图
       - 每 epoch 结束后更新
       - 10×10 矩阵，行=真实标签，列=预测标签
       - 颜色：浅黄→深红
    """
    
    # 类别名称
    class_names = [
        'T恤/上衣', '裤子', '套头衫', '裙子', '外套',
        '凉鞋', '衬衫', '运动鞋', '包', '短靴'
    ]
    
    def __init__(self, num_epochs=5):
        self.num_epochs = num_epochs
        
        # 初始化 matplotlib 图形
        plt.ion()  # 开启交互模式
        self.fig = plt.figure(figsize=(16, 12))
        self.fig.suptitle('Fashion-MNIST 训练监控', fontsize=16, fontweight='bold')
        
        # 使用 GridSpec 布局
        gs = GridSpec(2, 2, figure=self.fig, hspace=0.3, wspace=0.25)
        
        # 创建 4 个子图
        self.ax_loss = self.fig.add_subplot(gs[0, 0])      # 左上：损失曲线
        self.ax_acc = self.fig.add_subplot(gs[0, 1])        # 右上：准确率曲线
        self.ax_samples = self.fig.add_subplot(gs[1, 0])    # 左下：预测样本
        self.ax_confusion = self.fig.add_subplot(gs[1, 1])  # 右下：混淆矩阵
        
        # 存储数据
        self.train_losses = []    # 训练损失（每 batch）
        self.train_accs = []      # 训练准确率（每 epoch）
        self.val_losses = []      # 验证损失（每 epoch）
        self.val_accs = []        # 验证准确率（每 epoch）
        
        # 存储用于绘制的验证损失点（对应 batch 索引）
        self.val_loss_batch_indices = []
        self.val_loss_values = []
        
        # 混淆矩阵
        self.confusion_matrix = None
        
        # 初始化子图样式
        self._init_axes()
        
    def _init_axes(self):
        """初始化各子图的样式"""
        # 损失曲线
        self.ax_loss.set_title('损失曲线', fontsize=12, fontweight='bold')
        self.ax_loss.set_xlabel('Batch 数')
        self.ax_loss.set_ylabel('损失值')
        self.ax_loss.grid(True, alpha=0.3)
        
        # 准确率曲线
        self.ax_acc.set_title('准确率曲线', fontsize=12, fontweight='bold')
        self.ax_acc.set_xlabel('Epoch 数')
        self.ax_acc.set_ylabel('准确率 (%)')
        self.ax_acc.set_ylim(0, 100)
        self.ax_acc.grid(True, alpha=0.3)
        
        # 预测样本
        self.ax_samples.set_title('预测样本示例 (3×3)', fontsize=12, fontweight='bold')
        self.ax_samples.axis('off')
        
        # 混淆矩阵
        self.ax_confusion.set_title('混淆矩阵', fontsize=12, fontweight='bold')
        
    def update_loss_curve(self, batch_idx, train_loss, current_epoch):
        """
        更新损失曲线（每 100 batch 调用一次）
        
        参数：
        - batch_idx: 当前 batch 索引（从 0 开始）
        - train_loss: 训练损失
        - current_epoch: 当前 epoch
        """
        # 存储数据
        self.train_losses.append(train_loss)
        
        # 清空并重新绘制
        self.ax_loss.clear()
        self.ax_loss.set_title('损失曲线', fontsize=12, fontweight='bold')
        self.ax_loss.set_xlabel('Batch 数')
        self.ax_loss.set_ylabel('损失值')
        self.ax_loss.grid(True, alpha=0.3)
        
        # 绘制训练损失（蓝线）
        batch_indices = list(range(1, len(self.train_losses) + 1))
        self.ax_loss.plot(batch_indices, self.train_losses, 'b-', linewidth=1.5, label='训练损失')
        
        # 绘制验证损失（橙色点）
        if len(self.val_loss_batch_indices) > 0:
            self.ax_loss.plot(self.val_loss_batch_indices, self.val_loss_values, 
                              'o', color='orange', markersize=6, label='验证损失')
        
        self.ax_loss.legend(loc='upper right')
        
    def update_acc_curve(self, epoch, train_acc, val_acc):
        """
        更新准确率曲线（每 epoch 结束后调用）
        
        参数：
        - epoch: 当前 epoch（从 1 开始）
        - train_acc: 训练准确率
        - val_acc: 验证准确率
        """
        self.train_accs.append(train_acc)
        self.val_accs.append(val_acc)
        
        # 清空并重新绘制
        self.ax_acc.clear()
        self.ax_acc.set_title('准确率曲线', fontsize=12, fontweight='bold')
        self.ax_acc.set_xlabel('Epoch 数')
        self.ax_acc.set_ylabel('准确率 (%)')
        self.ax_acc.set_ylim(0, 100)
        self.ax_acc.grid(True, alpha=0.3)
        
        epochs = list(range(1, len(self.train_accs) + 1))
        
        # 绘制训练准确率（绿线，带点）
        self.ax_acc.plot(epochs, self.train_accs, 'g-o', linewidth=2, markersize=6, label='训练准确率')
        
        # 绘制验证准确率（红线，带点）
        self.ax_acc.plot(epochs, self.val_accs, 'r-o', linewidth=2, markersize=6, label='验证准确率')
        
        self.ax_acc.legend(loc='lower right')
        self.ax_acc.set_xticks(epochs)
        
    def update_sample_grid(self, images, predictions, labels):
        """
        更新预测样本网格（每 200 batch 调用一次）
        
        参数：
        - images: 9 张图像 (9, 1, 28, 28)
        - predictions: 预测标签 (9,)
        - labels: 真实标签 (9,)
        """
        self.ax_samples.clear()
        self.ax_samples.set_title('预测样本示例 (3×3)', fontsize=12, fontweight='bold')
        self.ax_samples.axis('off')
        
        # 3×3 网格
        for idx in range(9):
            row = idx // 3
            col = idx % 3
            
            # 添加子图
            ax = self.ax_samples.inset_axes([col * 0.33, 0.66 - row * 0.33, 0.3, 0.3])
            
            # 显示图像
            img = images[idx].squeeze().cpu().numpy()
            ax.imshow(img, cmap='gray')
            ax.axis('off')
            
            # 确定颜色
            pred = predictions[idx].item()
            real = labels[idx].item()
            is_correct = (pred == real)
            color = 'green' if is_correct else 'red'
            
            # 添加标题
            ax.set_title(
                f'预测: {self.class_names[pred]}\n真实: {self.class_names[real]}',
                fontsize=7, color=color, fontweight='bold'
            )
            
    def update_confusion_matrix(self, y_true, y_pred):
        """
        更新混淆矩阵（每 epoch 结束后调用）
        
        参数：
        - y_true: 真实标签列表
        - y_pred: 预测标签列表
        """
        # 计算混淆矩阵
        self.confusion_matrix = np.zeros((10, 10), dtype=int)
        for t, p in zip(y_true, y_pred):
            self.confusion_matrix[t, p] += 1
        
        # 绘制
        self.ax_confusion.clear()
        self.ax_confusion.set_title('混淆矩阵', fontsize=12, fontweight='bold')
        
        # 归一化用于颜色显示
        norm_cm = self.confusion_matrix.astype(float) / self.confusion_matrix.sum(axis=1, keepdims=True)
        
        # 使用 YlOrRd 颜色映射（浅黄到深红）
        im = self.ax_confusion.imshow(norm_cm, interpolation='nearest', cmap='YlOrRd')
        
        # 添加颜色条
        plt.colorbar(im, ax=self.ax_confusion)
        
        # 设置标签
        self.ax_confusion.set_xticks(np.arange(10))
        self.ax_confusion.set_yticks(np.arange(10))
        self.ax_confusion.set_xticklabels(self.class_names, rotation=45, ha='right', fontsize=8)
        self.ax_confusion.set_yticklabels(self.class_names, fontsize=8)
        self.ax_confusion.set_xlabel('预测标签')
        self.ax_confusion.set_ylabel('真实标签')
        
        # 在每个格子中添加数字
        for i in range(10):
            for j in range(10):
                count = self.confusion_matrix[i, j]
                # 根据背景颜色选择文字颜色
                text_color = 'white' if norm_cm[i, j] > 0.5 else 'black'
                self.ax_confusion.text(j, i, str(count),
                                       ha='center', va='center', color=text_color, fontsize=7)
        
    def update_title(self, current_epoch, best_val_acc=None, is_finished=False):
        """
        更新窗口标题
        
        参数：
        - current_epoch: 当前 epoch
        - best_val_acc: 最佳验证准确率（训练完成时显示）
        - is_finished: 是否训练完成
        """
        if is_finished and best_val_acc is not None:
            self.fig.suptitle(f'训练完成！最佳验证准确率: {best_val_acc:.2f}%', 
                             fontsize=16, fontweight='bold', color='green')
        else:
            self.fig.suptitle(f'Fashion-MNIST 训练监控 - Epoch {current_epoch}/{self.num_epochs}', 
                             fontsize=16, fontweight='bold')
            
    def record_val_loss(self, batch_idx, val_loss):
        """
        记录验证损失，用于绘制损失曲线
        
        参数：
        - batch_idx: 当前总 batch 数（用于 X 轴位置）
        - val_loss: 验证损失
        """
        self.val_loss_batch_indices.append(batch_idx)
        self.val_loss_values.append(val_loss)
        
    def flush(self):
        """刷新显示"""
        plt.tight_layout(rect=[0, 0, 1, 0.96])  # 为标题留出空间
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        
    def freeze(self):
        """训练完成，保持窗口"""
        plt.ioff()
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.show()


class DummyVisualizer:
    """
    无 GUI 模式下的虚拟可视化器
    所有方法都不执行任何操作，用于在无法创建 GUI 窗口时使用
    """
    
    # 类别名称
    class_names = [
        'T恤/上衣', '裤子', '套头衫', '裙子', '外套',
        '凉鞋', '衬衫', '运动鞋', '包', '短靴'
    ]
    
    def __init__(self, num_epochs=5):
        self.num_epochs = num_epochs
        # 存储数据（即使不显示也保存，用于后续可能的保存）
        self.train_losses = []
        self.train_accs = []
        self.val_losses = []
        self.val_accs = []
        self.val_loss_batch_indices = []
        self.val_loss_values = []
        self.confusion_matrix = None
        
    def update_loss_curve(self, batch_idx, train_loss, current_epoch):
        self.train_losses.append(train_loss)
        
    def update_acc_curve(self, epoch, train_acc, val_acc):
        self.train_accs.append(train_acc)
        self.val_accs.append(val_acc)
        
    def update_sample_grid(self, images, predictions, labels):
        pass
        
    def update_confusion_matrix(self, y_true, y_pred):
        self.confusion_matrix = np.zeros((10, 10), dtype=int)
        for t, p in zip(y_true, y_pred):
            self.confusion_matrix[t, p] += 1
        
    def update_title(self, current_epoch, best_val_acc=None, is_finished=False):
        pass
            
    def record_val_loss(self, batch_idx, val_loss):
        self.val_loss_batch_indices.append(batch_idx)
        self.val_loss_values.append(val_loss)
        
    def flush(self):
        pass
        
    def freeze(self):
        pass


# ==================== 训练器类定义 ====================

class Trainer:
    """
    训练器类，负责数据加载、模型训练、验证和保存
    
    训练配置：
    - Epochs: 5
    - Batch size: 64
    - Learning rate: 0.001
    - Optimizer: Adam
    - Loss function: CrossEntropyLoss
    
    更新逻辑：
    - 每 100 个 training batch：打印日志 + 更新损失曲线
    - 每 200 个 training batch：更新预测样本网格
    - 每 epoch 结束：验证 + 更新准确率曲线 + 更新混淆矩阵 + 保存最佳模型
    """
    
    def __init__(self, model, device, num_epochs=5, batch_size=64, lr=0.001):
        self.model = model.to(device)
        self.device = device
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        
        # 损失函数和优化器
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        # 数据加载器（会在 prepare_data 中初始化）
        self.train_loader = None
        self.test_loader = None
        self.test_dataset = None  # 保存测试集引用，用于随机抽样
        
        # 训练统计
        self.best_val_acc = 0.0
        self.best_model_state = None
        
        # 总 batch 计数
        self.total_batches = 0
        
    def prepare_data(self):
        """准备 Fashion-MNIST 数据集，自动下载"""
        # 数据变换：转为 Tensor
        transform = transforms.Compose([
            transforms.ToTensor()
        ])
        
        # 下载并加载训练集
        print('正在加载 Fashion-MNIST 数据集...')
        train_dataset = datasets.FashionMNIST(
            root='./data',
            train=True,
            download=True,
            transform=transform
        )
        
        # 下载并加载测试集
        self.test_dataset = datasets.FashionMNIST(
            root='./data',
            train=False,
            download=True,
            transform=transform
        )
        
        # 创建 DataLoader
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True
        )
        
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False
        )
        
        print(f'训练集大小: {len(train_dataset)} 张')
        print(f'测试集大小: {len(self.test_dataset)} 张')
        print(f'类别数: 10 类')
        
    def train_epoch(self, epoch, visualizer):
        """
        训练一个 epoch
        
        参数：
        - epoch: 当前 epoch（从 1 开始）
        - visualizer: Visualizer 实例
        """
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (images, labels) in enumerate(self.train_loader):
            images, labels = images.to(self.device), labels.to(self.device)
            
            # 前向传播
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # 反向传播和优化
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # 统计
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            self.total_batches += 1
            
            # 每 100 个 batch 打印一次并更新损失曲线
            if (batch_idx + 1) % 100 == 0:
                avg_loss = running_loss / 100
                acc = 100. * correct / total
                
                # 打印
                print(f'Epoch [{epoch}/{self.num_epochs}], Step [{batch_idx + 1}/{len(self.train_loader)}], '
                      f'Loss: {avg_loss:.3f}, Acc: {acc:.1f}%')
                
                # 更新损失曲线
                visualizer.update_loss_curve(self.total_batches, avg_loss, epoch)
                visualizer.update_title(epoch)
                visualizer.flush()
                
                running_loss = 0.0
            
            # 每 200 个 batch 更新预测样本网格
            if (batch_idx + 1) % 200 == 0:
                self._update_sample_predictions(visualizer)
                
        # 计算本 epoch 的训练准确率
        train_acc = 100. * correct / total
        return train_acc
        
    def _update_sample_predictions(self, visualizer):
        """
        从整个测试集随机取 9 张图进行预测，更新样本网格
        
        参数：
        - visualizer: Visualizer 实例
        """
        self.model.eval()
        
        with torch.no_grad():
            # 从整个测试集（10000张）随机选 9 个索引
            dataset_size = len(self.test_dataset)
            random_indices = np.random.choice(dataset_size, 9, replace=False)
            
            # 收集这 9 张图和标签
            sample_images_list = []
            sample_labels_list = []
            
            for idx in random_indices:
                img, label = self.test_dataset[idx]
                sample_images_list.append(img)
                sample_labels_list.append(label)
            
            # 堆叠成 batch tensor: (9, 1, 28, 28)
            sample_images = torch.stack(sample_images_list).to(self.device)
            sample_labels = torch.tensor(sample_labels_list).to(self.device)
            
            # 预测
            outputs = self.model(sample_images)
            _, predictions = outputs.max(1)
            
            # 更新可视化
            visualizer.update_sample_grid(sample_images, predictions, sample_labels)
            visualizer.flush()
                
        self.model.train()
        
    def validate(self, epoch, train_acc, visualizer):
        """
        在测试集上验证
        
        参数：
        - epoch: 当前 epoch
        - train_acc: 训练准确率
        - visualizer: Visualizer 实例
        
        返回：
        - val_acc: 验证准确率
        """
        self.model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        
        # 用于混淆矩阵和 precision/recall
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in self.test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
        # 计算指标
        avg_val_loss = val_loss / len(self.test_loader)
        val_acc = 100. * correct / total
        
        # 打印验证结果
        print(f'\n--- Epoch {epoch} 验证结果 ---')
        print(f'验证损失: {avg_val_loss:.4f}')
        print(f'验证准确率: {val_acc:.2f}%')
        print('----------------------------\n')
        
        # 更新可视化
        # 1. 记录验证损失到损失曲线
        visualizer.record_val_loss(self.total_batches, avg_val_loss)
        
        # 2. 更新准确率曲线
        visualizer.update_acc_curve(epoch, train_acc, val_acc)
        
        # 3. 更新混淆矩阵
        visualizer.update_confusion_matrix(all_labels, all_preds)
        
        # 4. 更新标题并重绘
        visualizer.update_title(epoch)
        visualizer.flush()
        
        # 检查是否是最佳模型
        if val_acc > self.best_val_acc:
            self.best_val_acc = val_acc
            self.best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            print(f'*** 发现新的最佳模型！验证准确率: {val_acc:.2f}% ***\n')
            
        return val_acc, all_labels, all_preds
        
    def save_best_model(self, path='best_model.pth'):
        """保存最佳模型"""
        if self.best_model_state is not None:
            torch.save({
                'model_state_dict': self.best_model_state,
                'best_val_acc': self.best_val_acc
            }, path)
            print(f'最佳模型已保存到: {path}')
            print(f'最佳验证准确率: {self.best_val_acc:.2f}%')
        else:
            print('没有可保存的模型！')
            
    def train(self, visualizer):
        """
        完整训练流程
        
        参数：
        - visualizer: Visualizer 实例
        
        返回：
        - all_labels: 最后一个 epoch 的所有真实标签
        - all_preds: 最后一个 epoch 的所有预测标签
        """
        print('\n' + '=' * 50)
        print('开始训练...')
        print(f'训练配置:')
        print(f'  - Epochs: {self.num_epochs}')
        print(f'  - Batch size: {self.batch_size}')
        print(f'  - Optimizer: Adam')
        print(f'  - Learning rate: 0.001')
        print('=' * 50 + '\n')
        
        for epoch in range(1, self.num_epochs + 1):
            print(f'===== Epoch {epoch}/{self.num_epochs} =====')
            
            # 训练
            train_acc = self.train_epoch(epoch, visualizer)
            
            # 验证
            val_acc, all_labels, all_preds = self.validate(epoch, train_acc, visualizer)
            
        return all_labels, all_preds


# ==================== 辅助函数 ====================

def print_class_metrics(y_true, y_pred):
    """
    打印各类别的详细指标（Precision, Recall, F1-score）
    
    参数：
    - y_true: 真实标签列表
    - y_pred: 预测标签列表
    """
    class_names = [
        'T恤/上衣', '裤子', '套头衫', '裙子', '外套',
        '凉鞋', '衬衫', '运动鞋', '包', '短靴'
    ]
    
    # 使用 numpy 计算 precision, recall, f1-score（不依赖 sklearn）
    precision, recall, f1, support = calculate_metrics(y_true, y_pred, num_classes=10)
    
    print('\n' + '=' * 70)
    print('各类别详细指标')
    print('=' * 70)
    print(f'{"类别":<12} {"Precision":<12} {"Recall":<12} {"F1-score":<12} {"样本数":<10}')
    print('-' * 70)
    
    for i in range(10):
        print(f'{class_names[i]:<12} {precision[i]:<12.2%} {recall[i]:<12.2%} '
              f'{f1[i]:<12.2%} {support[i]:<10}')
        
    print('-' * 70)
    
    # 计算宏平均和微平均
    macro_prec, macro_rec, macro_f1 = calculate_macro_metrics(precision, recall, f1)
    micro_prec, micro_rec, micro_f1 = calculate_micro_metrics(y_true, y_pred, num_classes=10)
    
    print(f'{"宏平均(Macro)":<12} {macro_prec:<12.2%} {macro_rec:<12.2%} {macro_f1:<12.2%}')
    print(f'{"微平均(Micro)":<12} {micro_prec:<12.2%} {micro_rec:<12.2%} {micro_f1:<12.2%}')
    print('=' * 70 + '\n')


# ==================== 主函数 ====================

def main():
    """主函数入口"""
    print('=' * 60)
    print('Fashion-MNIST 深度学习实时训练可视化')
    print('=' * 60)
    
    # 检查 CUDA 是否可用
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu':
        print('使用 CPU 训练')
    else:
        print(f'使用 GPU 训练: {torch.cuda.get_device_name(0)}')
    
    # 显示 GUI 状态
    if GUI_AVAILABLE:
        print('可视化模式: 实时 GUI 可视化')
    else:
        print('可视化模式: 无 GUI 模式（仅命令行输出）')
    
    # 创建模型
    print('\n创建 SimpleCNN 模型...')
    model = SimpleCNN()
    
    # 打印模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f'模型参数量: {total_params:,} (约 {total_params//10000} 万)')
    
    # 创建训练器
    trainer = Trainer(model, device, num_epochs=5, batch_size=64, lr=0.001)
    
    # 准备数据
    trainer.prepare_data()
    
    # 创建可视化器（根据 GUI 是否可用选择）
    if GUI_AVAILABLE:
        try:
            visualizer = Visualizer(num_epochs=5)
            visualizer.update_title(1)
            visualizer.flush()
        except Exception as e:
            print(f"警告: 创建 GUI 可视化器失败，将使用无 GUI 模式: {e}")
            visualizer = DummyVisualizer(num_epochs=5)
    else:
        visualizer = DummyVisualizer(num_epochs=5)
    
    # 开始训练
    all_labels, all_preds = trainer.train(visualizer)
    
    # 训练完成
    print('\n' + '=' * 60)
    print('训练完成！')
    print('=' * 60)
    
    # 保存最佳模型
    trainer.save_best_model('best_model.pth')
    
    # 打印各类别详细指标
    print_class_metrics(all_labels, all_preds)
    
    # 如果是 GUI 模式，更新可视化标题
    if GUI_AVAILABLE and isinstance(visualizer, Visualizer):
        visualizer.update_title(5, trainer.best_val_acc, is_finished=True)
        visualizer.flush()
        print('关闭图形窗口以退出程序...')
        visualizer.freeze()
    else:
        print('无 GUI 模式，程序已完成。')


if __name__ == '__main__':
    main()
