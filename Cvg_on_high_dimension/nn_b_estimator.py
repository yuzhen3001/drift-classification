import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import copy
import sys
from tqdm import tqdm


# Build a ReLU MLP with a linear output layer.
class Net(nn.Module):
    def __init__(self, layer_sizes):
        super(Net, self).__init__()
        layers = []
        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
            if i < len(layer_sizes) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class DriftEstimator:
    def __init__(self, models, layer_sizes,device):
        self.models = models
        self.layer_sizes = layer_sizes
        self.device = device
        for model in self.models:
            model.eval()

    def __call__(self, x_tensor):
        if not torch.is_tensor(x_tensor):
            x_tensor = torch.tensor(x_tensor, dtype=torch.float32, device=self.device)
        else:
            x_tensor = x_tensor.to(device=self.device, dtype=torch.float32)
        outputs = []
        with torch.no_grad():
            for i, model in enumerate(self.models):
                y_pred = model(x_tensor)
                outputs.append(y_pred)
        return torch.cat(outputs, dim=1)

    def state_dict(self):
        return {
            "layer_sizes": self.layer_sizes,
            "state_dicts": [
                {k: v.detach().cpu() for k, v in model.state_dict().items()}
                for model in self.models
            ],
        }

    def save(self, path):
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path, device):
        payload = torch.load(path, map_location=device)
        layer_sizes = payload["layer_sizes"]
        models = []
        for state_dict in payload["state_dicts"]:
            model = Net(layer_sizes).to(device)
            model.load_state_dict(state_dict)
            model.eval()
            models.append(model)
        return cls(
            models=models,
            layer_sizes=layer_sizes,
            device=device,
        )

 # Keep at most s effective parameters, then clip all weights to [-1, 1].
def apply_constraints(model, s):
    with torch.no_grad():
        all_params_list = []
        for param in model.parameters():
            all_params_list.append(param.data.view(-1))
        all_params = torch.cat(all_params_list)

        nonzero_mask = (all_params.abs() > 1e-6)
        nonzero_count = nonzero_mask.sum().item()

        if nonzero_count > s:
            sorted_vals, _ = torch.sort(all_params.abs())
            threshold = sorted_vals[-s]
            for param in model.parameters():
                mask = (param.data.abs() < threshold)
                param.data[mask] = 0.0

        for param in model.parameters():
            param.data.clamp_(-1, 1)

# Train model without early stop.
def train_model_without_early_stop(loader, model, num_epochs, s_max, device,
                                   optimizer=None, early_stop_threshold=None):
    if optimizer is None:
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    model.train()
    epoch_iter = tqdm(range(num_epochs), desc="train", leave=True,
                      file=sys.stdout, dynamic_ncols=True)
    for epoch in epoch_iter:
        epoch_loss = 0.0
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            apply_constraints(model, s_max)
            epoch_loss += loss.item() * batch_x.size(0)
        epoch_loss /= len(loader.dataset)
        epoch_iter.set_postfix({"loss": f"{epoch_loss:.6f}"})
        if early_stop_threshold and epoch_loss < early_stop_threshold:
            tqdm.write(f"Loss threshold {early_stop_threshold:.6f}, stop at {epoch + 1}",file=sys.stdout)
            break
    epoch_iter.close()

    return model

def _eval_mse_and_b_mse(loader, model, device, oracle_b_val=None, y_mean=0.0, y_std=1.0):
    criterion = nn.MSELoss()
    model.eval()
    total_loss = 0.0
    total_b_mse = 0.0
    start = 0
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            outputs_std = model(batch_x)
            loss = criterion(outputs_std, batch_y)
            total_loss += loss.item() * batch_x.size(0)
            start += batch_x.size(0)

    avg_loss = total_loss / len(loader.dataset)
    if oracle_b_val is None:
        return avg_loss, None
    return avg_loss, total_b_mse / len(loader.dataset)

# Train model with early stop.
def train_model_with_val_early_stop(train_loader, val_loader, model, num_epochs, s_max, device,
                                    patience, lr, tqdm_desc, return_best_epoch=False, optimizer=None):
    if optimizer is None:
        optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    no_improve_epochs = 0

    epoch_iter = tqdm(range(num_epochs), desc=tqdm_desc, leave=True, file=sys.stdout, dynamic_ncols=True)
    for epoch in epoch_iter:
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            apply_constraints(model, s_max)
            train_loss += loss.item() * batch_x.size(0)
        train_loss /= len(train_loader.dataset)

        val_loss, _ = _eval_mse_and_b_mse(val_loader, model, device)
        postfix = {"train": f"{train_loss:.6f}", "val": f"{val_loss:.6f}"}
        epoch_iter.set_postfix(postfix)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= patience:
                tqdm.write(f"Early stop (best val_loss: {best_val_loss:.6f}, )", file=sys.stdout)
                break
    epoch_iter.close()

    if best_state is not None:
        model.load_state_dict(best_state)
    if return_best_epoch:
        return model, best_epoch
    return model

# Estimate drift function from paths.
def estimate_drift_from_paths(X_paths, layer_sizes, s_max, device,
                              val_ratio=0.5, patience=20, batch_size=256, lr=1e-3, refit_full_data=True):
    N, n, d = X_paths.shape
    dt = 1 / (n-1)
    n_val = int(N * val_ratio)
    perm = np.random.permutation(N)
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    X_train_paths = X_paths[train_idx]
    X_val_paths = X_paths[val_idx]
    X_train = X_train_paths[:, :-1, :].reshape(-1, d)
    X_val = X_val_paths[:, :-1, :].reshape(-1, d)
    X_full = X_paths[:, :-1, :].reshape(-1, d)

    trained_models = []
    for i in range(d):
        Y_train = (X_train_paths[:, 1:, i] - X_train_paths[:, :-1, i]) / dt
        Y_val = (X_val_paths[:, 1:, i] - X_val_paths[:, :-1, i]) / dt
        Y_train = Y_train.reshape(-1, 1)
        Y_val = Y_val.reshape(-1, 1)

        train_loader = load_tensor(batch_size=batch_size, X_data=X_train, Y_data=Y_train, shuffle=True)
        val_loader = load_tensor(batch_size=batch_size, X_data=X_val, Y_data=Y_val, shuffle=False)
        model_init = Net(layer_sizes).to(device)
        if refit_full_data:
            model_i, best_epoch = train_model_with_val_early_stop(
                train_loader=train_loader,
                val_loader=val_loader,
                model=model_init,
                num_epochs=200,
                s_max=s_max,
                device=device,
                patience=patience,
                lr=lr,
                tqdm_desc=f"dim {i + 1}/{d}",
                return_best_epoch=True,
            )

            refit_epochs = int(best_epoch / (1 - val_ratio))
            refit_epochs = max(1, refit_epochs)
            Y_full = (X_paths[:, 1:, i] - X_paths[:, :-1, i]) / dt
            Y_full = Y_full.reshape(-1, 1)
            full_loader = load_tensor(batch_size=batch_size,X_data=X_full,Y_data=Y_full,shuffle=True)
            model_full = Net(layer_sizes).to(device)
            model_full = train_model_without_early_stop(
                loader=full_loader,
                model=model_full,
                num_epochs=refit_epochs,
                s_max=s_max,
                device=device,
                optimizer=optim.Adam(model_full.parameters(), lr=lr),
            )
            model_full.eval()
            trained_models.append(model_full)
        else:
            model_i = train_model_with_val_early_stop(
                train_loader=train_loader,
                val_loader=val_loader,
                model=model_init,
                num_epochs=200,
                s_max=s_max,
                device=device,
                patience=patience,
                lr=lr,
                tqdm_desc=f"dim {i + 1}/{d}",
            )
            model_i.eval()
            trained_models.append(model_i)

    return DriftEstimator(models=trained_models, layer_sizes=layer_sizes,device=device)


class MyDataLoader:
    def __init__(self, X_tensor, Y_tensor, batch_size=256, shuffle=True):
        self.X_tensor = X_tensor
        self.Y_tensor = Y_tensor
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_samples = len(X_tensor)
        self.dataset = self.X_tensor

    def __iter__(self):
        self.indices = np.arange(self.num_samples)
        if self.shuffle:
            np.random.shuffle(self.indices)
        self.current = 0
        return self

    def __next__(self):
        if self.current >= self.num_samples:
            raise StopIteration
        batch_indices = self.indices[self.current:self.current + self.batch_size]
        batch_x = self.X_tensor[batch_indices]
        batch_y = self.Y_tensor[batch_indices]
        self.current += self.batch_size
        return batch_x, batch_y

    def __len__(self):
        return (self.num_samples + self.batch_size - 1) // self.batch_size

def load_tensor(batch_size, X_data, Y_data, shuffle=True):
    X_tensor = torch.tensor(X_data, dtype=torch.float32)
    Y_tensor = torch.tensor(Y_data, dtype=torch.float32)
    loader = MyDataLoader(X_tensor, Y_tensor, batch_size=batch_size, shuffle=shuffle)
    return loader
