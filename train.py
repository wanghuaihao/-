# -*- coding: utf-8 -*- #

# -----------------------------------------------------------------------
# File Name:    train.py
# Version:      ver1_0
# Created:      2024/06/17
# Description:  本文件定义了模型的训练流程
#               ★★★请在空白处填写适当的语句，将模型训练流程补充完整★★★
# -----------------------------------------------------------------------

import torch
from torch import nn
import json
from torchvision.transforms import ToTensor, Compose, RandomHorizontalFlip, ColorJitter
from torch.utils.data import DataLoader
from dataset import CustomDataset
from model import CustomNet
from transforms import RandomBackgroundTransform


def train_loop(epoch, dataloader, model, loss_fn, optimizer, scheduler, device):
    """定义训练流程。
    :param epoch: 定义训练的总轮次
    :param dataloader: 数据加载器
    :param model: 模型，需在model.py文件中定义好
    :param loss_fn: 损失函数
    :param optimizer: 优化器
    :param scheduler: 学习率调度器
    :param device: 训练设备，即使用哪一块CPU、GPU进行训练
    """
    # 将模型置为训练模式
    model.train()

    log = []

    # START----------------------------------------------------------
    for e in range(epoch):
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        for batch, data in enumerate(dataloader):
            images = data['image'].to(device)
            labels = data['label'].to(device)

            pred = model(images)
            loss = loss_fn(pred, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = torch.max(pred, 1)
            total_correct += (predicted == labels).sum().item()
            total_samples += labels.size(0)

        avg_loss = total_loss / len(dataloader)
        accuracy = total_correct / total_samples
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch [{e + 1:3d}/{epoch}]  Loss: {avg_loss:.4f}  "
              f"Acc: {accuracy:.2%}  LR: {current_lr:.6f}")

        log.append({
            'epoch': e + 1,
            'loss': round(avg_loss, 4),
            'accuracy': round(accuracy, 4),
            'lr': current_lr
        })

        scheduler.step(avg_loss)
    # END------------------------------------------------------------

    # 保存模型
    torch.save(model, './models/model.pkl')

    return log


if __name__ == "__main__":
    # 定义模型超参数
    BATCH_SIZE = 64
    LEARNING_RATE = 1e-3
    EPOCH = 30

    # 模型实例化
    model = CustomNet()
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    model.to(device)

    # 随机背景增强 + 标准增强，模拟真实拍照场景
    train_transform = lambda: Compose([
        RandomBackgroundTransform(),
        RandomHorizontalFlip(),
        ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
        ToTensor()
    ])

    # 训练数据加载器
    train_dataloader = DataLoader(
        CustomDataset('./images/train.txt', './images/train', train_transform),
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    # 损失函数
    loss_fn = nn.CrossEntropyLoss()
    # 优化器（AdamW 比 Adam 泛化能力更强）
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    # 学习率调度器（当损失不下降时自动降低学习率）
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6
    )
    # 调用训练方法
    log = train_loop(EPOCH, train_dataloader, model, loss_fn, optimizer, scheduler, device)
    with open('./models/train_log.json', 'w', encoding='utf-8') as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    print('Training log saved to ./models/train_log.json')
