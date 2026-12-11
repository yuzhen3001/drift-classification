# Train a temporal convolutional classifier. As specified in Appendix C.1
import copy
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


device = "cuda" if torch.cuda.is_available() else "cpu"
criterion = nn.CrossEntropyLoss()


def build_xy_mlp(data_list):
    X = np.concatenate([data_list[0], data_list[1], data_list[2]], axis=0)
    y = np.concatenate([
        np.zeros(len(data_list[0]), dtype=np.int64),
        np.ones(len(data_list[1]), dtype=np.int64),
        2 * np.ones(len(data_list[2]), dtype=np.int64),
    ])
    X = X.squeeze(-1)
    return X, y


class PathVecDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        if self.chomp_size == 0:
            return x
        return x[:, :, : -self.chomp_size]


class TemporalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation, dropout=0.1):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation), Chomp1d(padding), nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=padding, dilation=dilation), Chomp1d(padding), nn.ReLU(), nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TCNClassifier(nn.Module):
    def __init__(self, channels=(32, 64, 64), kernel_size=3, dropout=0.1, n_classes=3):
        super().__init__()
        layers = []
        in_ch = 1
        for i, out_ch in enumerate(channels):
            layers.append(TemporalBlock(in_ch=in_ch, out_ch=out_ch, kernel_size=kernel_size, dilation=2**i, dropout=dropout))
            in_ch = out_ch
        self.tcn = nn.Sequential(*layers)
        self.head = nn.Linear(in_ch, n_classes)

    def forward(self, x):
        # x: (B, T), convert to (B, C=1, T)
        x = x.unsqueeze(1)
        h = self.tcn(x)
        h = h.mean(dim=-1)
        return self.head(h)


def make_model(_input_dim, cfg):
    return TCNClassifier(channels=cfg["channels"], kernel_size=cfg["kernel_size"], dropout=cfg["dropout"], n_classes=3).to(device)


@torch.no_grad()
def eval_loader(model, loader):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    for Xb, yb in loader:
        Xb, yb = Xb.to(device), yb.to(device)
        logits = model(Xb)
        loss = criterion(logits, yb)
        loss_sum += loss.item() * len(yb)
        pred = logits.argmax(dim=1)
        correct += (pred == yb).sum().item()
        total += len(yb)
    return loss_sum / total, correct / total


def train_one_config(X_tr, y_tr, X_val, y_val, X_test, y_test, cfg, seed=0, return_best_epoch=False):
    set_seed(seed)

    train_loader = DataLoader(PathVecDataset(X_tr, y_tr), batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(PathVecDataset(X_val, y_val), batch_size=512, shuffle=False)
    test_loader = DataLoader(PathVecDataset(X_test, y_test), batch_size=1024, shuffle=False)

    model = make_model(X_tr.shape[1], cfg)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])

    best_val_acc = -1.0
    best_state = None
    best_epoch = 0
    bad = 0

    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(Xb), yb)
            loss.backward()
            optimizer.step()

        _, val_acc = eval_loader(model, val_loader)
        if val_acc > best_val_acc + 1e-6:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            bad = 0
        else:
            bad += 1

        if bad >= cfg["patience"]:
            break

    model.load_state_dict(best_state)
    _, test_acc = eval_loader(model, test_loader)
    if return_best_epoch:
        return best_val_acc, test_acc, model, best_epoch
    return best_val_acc, test_acc, model


def train_full_config(X_train, y_train, X_test, y_test, cfg, num_epochs, seed=0):
    set_seed(seed)

    train_loader = DataLoader(PathVecDataset(X_train, y_train), batch_size=cfg["batch_size"], shuffle=True)
    test_loader = DataLoader(PathVecDataset(X_test, y_test), batch_size=1024, shuffle=False)

    model = make_model(X_train.shape[1], cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])

    for _ in range(1, num_epochs + 1):
        model.train()
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(Xb), yb)
            loss.backward()
            optimizer.step()

    _, test_acc = eval_loader(model, test_loader)
    return test_acc, model
