import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from pathlib import Path
import sys
from torch.utils.data import DataLoader
from tqdm import tqdm


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


log_path = Path(__file__).resolve().parent / "run.log"
output_dir = Path(__file__).resolve().parent
log_file = open(log_path, "w", encoding="utf-8")
sys.stdout = Tee(sys.stdout, log_file)
sys.stderr = Tee(sys.stderr, log_file)

# 设备选择
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

train_trans = transforms.Compose(
        [
            # transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )
test_trans = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
trainset = torchvision.datasets.SVHN(root='./data', split="train", download=True, transform=train_trans)
testset = torchvision.datasets.SVHN(root='./data', split="test", download=True, transform=train_trans)

# 数据加载函数
def get_dataloaders(batch_size):
    train_trans = transforms.Compose(
        [
            # transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )
    test_trans = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    trainset = torchvision.datasets.SVHN(root='./data', split="train", download=True, transform=train_trans)
    testset = torchvision.datasets.SVHN(root='./data', split="test", download=True, transform=test_trans)
    num_workers = 2
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return trainloader, testloader

# CNN 模型
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
    
def count_parameters(model):
    total = sum([param.nelement() for param in model.parameters()])
    print("Number of parameter: %.2fM" % (total / 1e6))
    return total

model_test = CNN()
total = count_parameters(model_test)

##################################################
# 请勿修改此单元格中的代码
##################################################

# 评估指标累加器
class Accumulator:
    def __init__(self, n):
        self.data = [0.0] * n

    def add(self, *args):
        self.data = [a + float(b) for a, b in zip(self.data, args)]

    def reset(self):
        self.data = [0.0] * len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

# 计算准确率
def accuracy(y_hat, y_true):
    y_pred = y_hat.argmax(dim=1)
    return (y_pred == y_true).float().mean().item()



# 训练函数
def train_epoch(net, train_iter, loss_fn, optimizer):
    net.train()
    device = next(net.parameters()).device
    metrics = Accumulator(3)
    for X, y in train_iter:
        #TODO 将X，y放置到device上
        X, y = X.to(device), y.to(device)

        optimizer.zero_grad()
        y_hat = net(X)
        loss = loss_fn(y_hat, y)
        loss.backward()
        optimizer.step()
        metrics.add(loss.item() * len(y), accuracy(y_hat, y) * len(y), len(y))
    return metrics[0] / metrics[2], metrics[1] / metrics[2]

# 评估函数
@torch.no_grad()
def eval_model(net, test_iter, loss_fn):
    net.eval()
    device = next(net.parameters()).device
    metrics = Accumulator(3)
    for X, y in test_iter:
        X, y = X.to(device), y.to(device)
        y_hat = net(X)
        loss = loss_fn(y_hat, y)
        metrics.add(loss.item() * len(y), accuracy(y_hat, y) * len(y), len(y))
    return metrics[0] / metrics[2], metrics[1] / metrics[2]


# # optuna调参示例
# import optuna
# import math

# # 目标函数
# def objective(trial):
#     x = trial.suggest_float("x", 0, 2 * math.pi)  #设置参数x的范围
#     y = trial.suggest_categorical("y", [1, 3, 5, 7, 9]) #设置参数y的范围

#     value = math.sin(x) + math.log(y + 1)      #目标函数
#     return value

# # 调优过程
# study = optuna.create_study(direction="maximize")
# study.optimize(objective, n_trials=10)

# # 输出结果
# print("Best value:", study.best_value)
# print("Best parameters:", study.best_params)

# Optuna 超参数优化
def objective(trial):

    batch_size = trial.suggest_categorical('batch_size', [64, 128, 256])
    epochs = trial.suggest_int('epochs', 8, 12)
    lr = trial.suggest_float('lr', 1e-3, 5e-2, log=True)
    momentum = trial.suggest_float('momentum', 0.80, 0.98)

    trainloader, testloader = get_dataloaders(batch_size)
    model = CNN().to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, nesterov=True)
    best_test_acc = 0
    for epoch in tqdm(range(epochs), leave=False):
        train_epoch(model, trainloader, loss_fn, optimizer)
        _, test_acc = eval_model(model, testloader, loss_fn)
        best_test_acc = max(best_test_acc, test_acc)
        trial.report(best_test_acc, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()

    return best_test_acc

# 运行Optuna
study = optuna.create_study(
    direction='maximize',
    sampler=optuna.samplers.TPESampler(seed=42),
    pruner=optuna.pruners.MedianPruner(n_warmup_steps=3),
)
study.optimize(objective, n_trials=10)

# 保存结果到 CSV 文件
results_df = pd.DataFrame([{**trial.params, "test_acc": trial.value} for trial in study.trials])
results_csv_path = output_dir / "optuna_results.csv"
results_df.to_csv(results_csv_path, index=False)
print(f"Saved Optuna results to: {results_csv_path}")

# 输出最佳参数和结果
best_trial = study.best_trial
print(f"Best parameters: {best_trial.params}")
print(f"Best test accuracy: {best_trial.value}")

# 使用最优超参数进行训练
def train_best_model():
    batch_size = 256
    epochs = 11
    lr = 0.03946212980759095
    momentum = 0.9610689230769768

    trainloader, testloader = get_dataloaders(batch_size)
    model = CNN().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, nesterov=True)

    train_losses, test_losses, train_accs, test_accs = [], [], [], []
    for epoch in range(epochs):
        train_loss, train_acc = train_epoch(model, trainloader, loss_fn, optimizer)
        test_loss, test_acc = eval_model(model, testloader, loss_fn)
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        train_accs.append(train_acc)
        test_accs.append(test_acc)
        print(f"Epoch {epoch+1}: Train Loss {train_loss:.4f}, Train Acc {train_acc:.4f}, Test Loss {test_loss:.4f}, Test Acc {test_acc:.4f}")
    return train_losses, test_losses, train_accs, test_accs

# 绘制学习曲线
def plot_learning_curves(train_losses, test_losses, train_accs, test_accs):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    axs[0].plot(train_losses, label='Train Loss')
    axs[0].plot(test_losses, label='Test Loss')
    axs[0].set_xlabel('Epoch')
    axs[0].set_ylabel('Loss')
    axs[0].legend()
    axs[1].plot(train_accs, label='Train Accuracy')
    axs[1].plot(test_accs, label='Test Accuracy')
    axs[1].axhline(y=0.9, color='b', linestyle='--')  # 添加 y=0.9 的参考线
    axs[1].set_xlabel('Epoch')
    axs[1].set_ylabel('Accuracy')
    axs[1].legend()
    figure_path = output_dir / "learning_curves.png"
    fig.tight_layout()
    fig.savefig(figure_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved learning curves to: {figure_path}")

# 训练最终模型
train_losses, test_losses, train_accs, test_accs = train_best_model()
plot_learning_curves(train_losses, test_losses, train_accs, test_accs)

print("Best test_accuaracy: ", max(test_accs))
