# Train a Transformer classifier. As specified in Appendix C.1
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


class TransformerClassifier(nn.Module):
    def __init__(self, seq_len, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.1, n_classes=3):
        super().__init__()
        self.in_proj = nn.Linear(1, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len, d_model))
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x):
        # x: (B, T), convert to (B, T, C=1)
        x = x.unsqueeze(-1)
        h = self.in_proj(x) + self.pos_embed
        h = self.encoder(h)
        h = self.norm(h.mean(dim=1))
        return self.head(h)


def make_model(input_dim, cfg):
    return TransformerClassifier(seq_len=input_dim, d_model=cfg["d_model"], nhead=cfg["nhead"], num_layers=cfg["num_layers"], dim_feedforward=cfg["dim_feedforward"], dropout=cfg["dropout"], n_classes=3).to(device)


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
