# -*- coding: utf-8 -*- #

# -----------------------------------------------------------------------
# File Name:    test.py
# Version:      ver1_0
# Created:      2024/06/17
# Description:  本文件定义了模型的测试流程
#               ★★★请在空白处填写适当的语句，将模型测试流程补充完整★★★
# -----------------------------------------------------------------------

import torch
import json
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor
from dataset import CustomDataset


def test(dataloader, model, device):
    """定义测试流程。
    :param dataloader: 数据加载器
    :param model: 训练好的模型
    :param device: 测试使用的设备，即使用哪一块CPU、GPU进行模型测试
    """
    # 将模型置为评估（测试）模式
    model.eval()

    size = len(dataloader.dataset)  # 测试集样本总数
    correct_num = 0                 # 预测正确的样本数
    all_preds = []
    all_labels = []

    # START----------------------------------------------------------
    with torch.no_grad():
        for data in dataloader:
            images = data['image'].to(device)
            labels = data['label'].to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            correct_num += (predicted == labels).sum().item()
            all_preds.extend(predicted.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    accuracy = correct_num / size
    print(f"Test Accuracy: {accuracy:.2%} ({correct_num}/{size})")
    # END------------------------------------------------------------

    return accuracy, all_preds, all_labels


if __name__ == "__main__":
    # 加载训练好的模型
    model = torch.load('./models/model.pkl', map_location='cpu', weights_only=False)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    model.to(device)

    # 测试数据加载器
    test_dataloader = DataLoader(CustomDataset('./images/test.txt', './images/test', ToTensor),
                                 batch_size=32)
    # 运行测试函数
    accuracy, preds, labels = test(test_dataloader, model, device)
    with open('./models/test_log.json', 'w', encoding='utf-8') as f:
        json.dump({'accuracy': accuracy, 'preds': preds, 'labels': labels}, f, ensure_ascii=False)
    print('Test log saved to ./models/test_log.json')
