from torch.utils.data import TensorDataset, DataLoader
import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import pandas as pd

# ======================
# 0. Matplotlib 中文/设备
# ======================
rcParams['font.sans-serif'] = ['SimHei']   # 或 'Microsoft YaHei'
rcParams['axes.unicode_minus'] = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ======================
# 1. 数据加载
# ======================
def read_excel_files(folder_path):
    """读取指定文件夹中的所有Excel文件并返回numpy数组"""
    excel_files = sorted(glob.glob(os.path.join(folder_path, '*.xlsx')))  # 按文件名排序
    data_list = [pd.read_excel(file, header=None).values for file in excel_files]
    return np.array(data_list)

# --- 修改为你的路径 ---
train_X_folders = [
    'E://py-project//UNET反演//反演结果//三维//2//7//train//group1',
    'E://py-project//UNET反演//反演结果//三维//2//7//train//group2',
    'E://py-project//UNET反演//反演结果//三维//2//7//train//group3',
    'E://py-project//UNET反演//反演结果//三维//2//7//train//group4'
]
train_Y_folders = [
    'E://py-project//UNET反演//反演结果//三维//2//7(介电常数)//train//group1',
    'E://py-project//UNET反演//反演结果//三维//2//7(介电常数)//train//group2',
    'E://py-project//UNET反演//反演结果//三维//2//7(介电常数)//train//group3',
    'E://py-project//UNET反演//反演结果//三维//2//7(介电常数)//train//group4'
]

X_train_list, Y_train_list = [], []
for train_X_folder, train_Y_folder in zip(train_X_folders, train_Y_folders):
    X_train_files = sorted(glob.glob(os.path.join(train_X_folder, '*.xlsx')))
    Y_train_files = sorted(glob.glob(os.path.join(train_Y_folder, '*.xlsx')))
    assert len(X_train_files) == len(Y_train_files), "训练集输入和目标文件数量不一致"
    X_train_list.append(np.array([pd.read_excel(file, header=None).values for file in X_train_files]))
    Y_train_list.append(np.array([pd.read_excel(file, header=None).values for file in Y_train_files]))

X_train = np.concatenate(X_train_list, axis=0)
Y_train = np.concatenate(Y_train_list, axis=0)

print(f"训练集 X shape: {X_train.shape}, Y shape: {Y_train.shape}")

test_X_folder = 'E://py-project//UNET反演//反演结果//三维//2//7//test'
test_Y_folder = 'E://py-project//UNET反演//反演结果//三维//2//7(介电常数)//test'
X_test = read_excel_files(test_X_folder)
Y_test = read_excel_files(test_Y_folder)
print(f"测试集 X shape: {X_test.shape}, Y shape: {Y_test.shape}")

# 转 Tensor + 通道维
X_train = torch.FloatTensor(X_train).unsqueeze(1).to(device)  # [N,1,H,W]
Y_train = torch.FloatTensor(Y_train).unsqueeze(1).to(device)
X_test  = torch.FloatTensor(X_test ).unsqueeze(1).to(device)
Y_test  = torch.FloatTensor(Y_test ).unsqueeze(1).to(device)

# 数据集/加载器
batch_size = 16
train_dataset = TensorDataset(X_train, Y_train)
test_dataset  = TensorDataset(X_test,  Y_test)
train_loader  = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader   = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False)

# ======================
# 2. 模型定义（与你原来一致）
# ======================
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x
        out = self.block(x)
        out += residual
        return self.relu(out)

class pub2D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(pub2D, self).__init__()
        self.initial = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.resblock1 = ResidualBlock(out_channels)
        self.resblock2 = ResidualBlock(out_channels)

    def forward(self, x):
        c1 = self.initial(x)
        c2 = self.resblock1(c1)
        c3 = self.resblock2(c2)
        return torch.cat((c1, c2, c3), dim=1)

class down2D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(down2D, self).__init__()
        self.pub = pub2D(in_channels, out_channels)
        self.pool = nn.MaxPool2d(2, stride=2)

    def forward(self, x):
        x = self.pub(x)
        return x, self.pool(x)

class up2D(nn.Module):
    def __init__(self, in_channels, out_channels, sample=False):
        super(up2D, self).__init__()
        if sample:
            self.sample = nn.Upsample(scale_factor=2, mode='nearest')
        else:
            self.sample = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
        self.pub = pub2D(in_channels // 2 + out_channels, out_channels)

    def forward(self, x, x1):
        x = self.sample(x)
        # 尺寸对齐
        diffY = x1.size(2) - x.size(2)
        diffX = x1.size(3) - x.size(3)
        if diffY != 0 or diffX != 0:
            x = nn.functional.pad(
                x, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2]
            )
        x = torch.cat((x, x1), dim=1)
        x = self.pub(x)
        return x

class InvNetModel_ff_2D(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, f_num=[8, 16, 32, 64, 128], n=3, sample=False):
        super(InvNetModel_ff_2D, self).__init__()
        self.down1 = down2D(in_channels, f_num[0])
        self.down2 = down2D(f_num[0]*n, f_num[1])
        self.down3 = down2D(f_num[1]*n, f_num[2])
        self.down4 = down2D(f_num[2]*n, f_num[3])
        self.bridge = pub2D(f_num[3]*n, f_num[4])
        self.up4 = up2D(f_num[4]*n, f_num[3], sample)
        self.up3 = up2D(f_num[3]*n, f_num[2], sample)
        self.up2 = up2D(f_num[2]*n, f_num[1], sample)
        self.up1 = up2D(f_num[1]*n, f_num[0], sample)
        self.con_last = nn.Conv2d(f_num[0]*3, out_channels, 1)

    def forward(self, x):
        x1, x = self.down1(x)
        x2, x = self.down2(x)
        x3, x = self.down3(x)
        x4, x = self.down4(x)
        x = self.bridge(x)
        x = self.up4(x, x4)
        x = self.up3(x, x3)
        x = self.up2(x, x2)
        x = self.up1(x, x1)
        out = self.con_last(x)
        out = nn.functional.interpolate(out, size=(304, 512), mode='bilinear', align_corners=False)
        return out  # 这是epsilon的“logits”，后面会softplus保证正数

# ======================
# 3. FDTD 模拟与物理损失（纯物理训练）
# ======================
@torch.jit.script_if_tracing
def _laplacian_2d(E: torch.Tensor, dz: float):
    # 对 H、W 两个方向做二阶中心差分，周期边界
    return (
        torch.roll(E, shifts=1, dims=1) +
        torch.roll(E, shifts=-1, dims=1) +
        torch.roll(E, shifts=1, dims=2) +
        torch.roll(E, shifts=-1, dims=2) -
        4.0 * E
    ) / (dz * dz)

def fdtd_simulate(predicted_epsilon, timesteps=20, sigma=0.01, dt=1e-3, dz=1e-2):
    """
    predicted_epsilon: (B,1,H,W), 正值
    返回 predicted_e_field: (B, T, H, W)
    """
    B, _, H, W = predicted_epsilon.shape
    device = predicted_epsilon.device

    # 初值（可按需加入源项/脉冲，这里使用零初值+数值噪声微扰避免全零）
    E_prev = torch.zeros((B, H, W), device=device)
    E_curr = torch.zeros((B, H, W), device=device)
    E_curr = E_curr + 1e-6 * torch.randn_like(E_curr)  # 轻微扰动，避免全零状态不演化

    eps = predicted_epsilon.squeeze(1)  # (B,H,W)
    fields = []

    # 时间推进（简化阻尼波动方程）
    # E_next = 2E_curr - E_prev + (dt^2/eps)*laplacian(E_curr) - (sigma*dt/eps)*(E_curr - E_prev)
    for _ in range(timesteps):
        lap = _laplacian_2d(E_curr, dz)
        E_next = (2.0 * E_curr - E_prev +
                  (dt * dt) * (lap / eps) -
                  (sigma * dt) * ((E_curr - E_prev) / eps))

        fields.append(E_next.unsqueeze(1))
        E_prev, E_curr = E_curr, E_next

    predicted_e_field = torch.cat(fields, dim=1)  # (B,T,H,W)
    return predicted_e_field

def fdtd_loss(predicted_epsilon, predicted_e_field, sigma=0.01, dt=1e-3, dz=1e-2):
    """
    predicted_epsilon: (B,1,H,W) 正值
    predicted_e_field: (B,T,H,W)
    计算离散化方程残差的 L2
    """
    # 时间二阶导
    d2E_dt2 = (torch.roll(predicted_e_field, 1, dims=1) +
               torch.roll(predicted_e_field, -1, dims=1) -
               2.0 * predicted_e_field) / (dt * dt)
    # 空间拉普拉斯
    d2E_dz2 = (
        torch.roll(predicted_e_field, 1, dims=2) +
        torch.roll(predicted_e_field, -1, dims=2) +
        torch.roll(predicted_e_field, 1, dims=3) +
        torch.roll(predicted_e_field, -1, dims=3) -
        4.0 * predicted_e_field
    ) / (dz * dz)
    # 时间一阶导
    dE_dt = (torch.roll(predicted_e_field, 1, dims=1) -
             torch.roll(predicted_e_field, -1, dims=1)) / (2.0 * dt)

    eps = predicted_epsilon.unsqueeze(1)  # (B,1,H,W) -> 与 (B,T,H,W) 广播
    eq_residual = d2E_dt2 - (d2E_dz2 / eps) + (sigma * dE_dt / eps)
    return torch.mean(eq_residual ** 2)

# ======================
# 4. 训练（物理损失）
# ======================
model = InvNetModel_ff_2D(in_channels=1, out_channels=1).to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-5)

# 物理超参（可根据稳定性调整）
timesteps = 20
sigma     = 0.01
dt        = 1e-3
dz        = 1e-2
eps_min   = 1.0   # 介电常数下限（空气约 ~1），可改成你的场景下界
num_epochs = 200

train_losses, test_losses = [], []

for epoch in range(num_epochs):
    # ---- train ----
    model.train()
    train_loss = 0.0
    for X_batch, _ in train_loader:
        optimizer.zero_grad()

        # 模型输出 -> softplus 保证正值；加下限防止过小
        eps_logits = model(X_batch)
        predicted_epsilon = torch.nn.functional.softplus(eps_logits) + eps_min   # (B,1,H,W)

        # 基于 epsilon 的内部 FDTD 时间推进
        predicted_e_field = fdtd_simulate(predicted_epsilon,
                                          timesteps=timesteps, sigma=sigma, dt=dt, dz=dz)

        # 纯物理损失
        loss = fdtd_loss(predicted_epsilon, predicted_e_field,
                         sigma=sigma, dt=dt, dz=dz)

        loss.backward()
        optimizer.step()
        train_loss += loss.item() * X_batch.size(0)

    train_loss /= len(train_dataset)
    train_losses.append(train_loss)

    # ---- test（物理损失评估，不回传）----
    model.eval()
    test_loss = 0.0
    with torch.no_grad():
        for X_batch, _ in test_loader:
            eps_logits = model(X_batch)
            predicted_epsilon = torch.nn.functional.softplus(eps_logits) + eps_min
            predicted_e_field = fdtd_simulate(predicted_epsilon,
                                              timesteps=timesteps, sigma=sigma, dt=dt, dz=dz)
            loss = fdtd_loss(predicted_epsilon, predicted_e_field,
                             sigma=sigma, dt=dt, dz=dz)
            test_loss += loss.item() * X_batch.size(0)
    test_loss /= len(test_dataset)
    test_losses.append(test_loss)

    scheduler.step()
    current_lr = optimizer.param_groups[0]['lr']
    print(f"Epoch [{epoch+1}/{num_epochs}]  Phys TrainLoss: {train_loss:.6f}  Phys TestLoss: {test_loss:.6f}  LR: {current_lr:.6f}")

# ======================
# 5. 结果可视化（损失曲线）
# ======================
plt.figure()
plt.plot(range(1, num_epochs+1), train_losses, label="Phys Train Loss")
plt.plot(range(1, num_epochs+1), test_losses, label="Phys Test Loss")
plt.legend()
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("纯物理损失训练曲线")
plt.tight_layout()
plt.show()

# ======================
# 6. 推理展示：对比预测epsilon与真实标签（仅展示，不参与损失）
# ======================
X_batch, y_batch = next(iter(test_loader))
X_sample, y_sample = X_batch[0].unsqueeze(0).to(device), y_batch[0].unsqueeze(0).to(device)

model.eval()
with torch.no_grad():
    eps_logits = model(X_sample)
    predicted_epsilon = torch.nn.functional.softplus(eps_logits) + eps_min

y_true = y_sample[0, 0].cpu().numpy()
y_pred = predicted_epsilon[0, 0].cpu().numpy()

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.imshow(y_true, cmap='jet', aspect='auto')
plt.colorbar()
plt.title("第一组真实介电常数分布（仅对比）")

plt.subplot(1, 2, 2)
plt.imshow(y_pred, cmap='jet', aspect='auto')
plt.colorbar()
plt.title("第一组预测介电常数分布（物理损失训练）")
plt.tight_layout()
plt.show()

# ======================
# 7. 结果保存（预测 vs 真实，只做留档）
# ======================
os.makedirs('saved_data/train/true', exist_ok=True)
os.makedirs('saved_data/train/pred', exist_ok=True)
os.makedirs('saved_data/test/true', exist_ok=True)
os.makedirs('saved_data/test/pred', exist_ok=True)
os.makedirs('saved_images/train/true', exist_ok=True)
os.makedirs('saved_images/train/pred', exist_ok=True)
os.makedirs('saved_images/test/true', exist_ok=True)
os.makedirs('saved_images/test/pred', exist_ok=True)

def save_results(dataset, save_type="test", batch_size=8):
    """保存模型预测的介电常数以及真实标签（真实标签仅用于对比/绘图）"""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    sample_idx = 0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            eps_logits = model(X_batch)
            predicted_epsilon = torch.nn.functional.softplus(eps_logits) + eps_min

            for i in range(X_batch.size(0)):
                y_true = y_batch[i, 0].cpu().numpy()
                y_pred = predicted_epsilon[i, 0].cpu().numpy()

                pd.DataFrame(y_true).to_excel(
                    f'saved_data/{save_type}/true/sample_{sample_idx}.xlsx',
                    index=False, header=False
                )
                pd.DataFrame(y_pred).to_excel(
                    f'saved_data/{save_type}/pred/sample_{sample_idx}.xlsx',
                    index=False, header=False
                )

                plt.figure(figsize=(6, 5))
                plt.imshow(y_true, cmap='jet', aspect='auto')
                plt.colorbar()
                plt.title(f"{save_type}样本 {sample_idx} - 真实分布（仅对比）")
                plt.tight_layout()
                plt.savefig(f'saved_images/{save_type}/true/sample_{sample_idx}.png', dpi=300)
                plt.close()

                plt.figure(figsize=(6, 5))
                plt.imshow(y_pred, cmap='jet', aspect='auto')
                plt.colorbar()
                plt.title(f"{save_type}样本 {sample_idx} - 预测分布（物理损失）")
                plt.tight_layout()
                plt.savefig(f'saved_images/{save_type}/pred/sample_{sample_idx}.png', dpi=300)
                plt.close()

                sample_idx += 1

    print(f"共保存 {sample_idx} 个 {save_type} 样本")

# 保存测试集结果（也可保存训练集）
save_results(test_dataset, "test", batch_size=8)
