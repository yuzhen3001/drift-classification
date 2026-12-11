# Evaluate the excess risk of NN-based plug-in classifier on Multi-stocks dataset introduce in Alouadi et al. (2025)
import numpy as np
import pickle
import os
import random
import time
import torch
from nn_b_estimator import estimate_drift_from_paths

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

HERE = os.path.dirname(os.path.abspath(__file__))
REAL_PATH = os.path.join(HERE, "SBTS", "X_stock.pt")
SBTS_PATH = os.path.join(HERE, "SBTS", "X_stock_sbts.pt")
SPLITS_PATH = os.path.join(HERE, "SBTS", "sbts_multistock_splits_seed987_neval20.npz")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def F_estimator_torch(path, b_func, sigma_func, dt=1 / 252):
    X = path[:-1]
    d_X = path[1:] - path[:-1]
    X_torch = torch.tensor(X, dtype=torch.float32, device=device)
    d_X_torch = torch.tensor(d_X, dtype=torch.float32, device=device)
    with torch.no_grad():
        b = b_func(X_torch)
        sigma = sigma_func(X_torch)
    sigma_scalar = torch.tensor(sigma, dtype=b.dtype, device=b.device)
    inv_sigma2 = 1.0 / (sigma_scalar * sigma_scalar)
    term1_stepwise = (b * d_X_torch).sum(dim=1) * inv_sigma2
    term2_stepwise = 0.5 * dt * (b * b).sum(dim=1) * inv_sigma2
    F = term1_stepwise - term2_stepwise
    return F.sum().item()


def load_paths(path):
    x = torch.load(path, map_location="cpu")
    if torch.is_tensor(x):
        x = x.numpy()
    return np.asarray(x, dtype=np.float32)


def main():
    results_dir = "./NN_plug_in"
    os.makedirs(results_dir, exist_ok=True)

    X_real = load_paths(REAL_PATH)
    X_sbts = load_paths(SBTS_PATH)
    assert X_real.ndim == 3 and X_sbts.ndim == 3
    assert X_real.shape[1:] == X_sbts.shape[1:]
    _, n_steps, dim = X_real.shape

    split_data = np.load(SPLITS_PATH)
    real_train_indices = split_data["real_train_indices"]
    real_test_indices = split_data["real_test_indices"]
    generated_train_indices = split_data["generated_train_indices"]
    generated_test_indices = split_data["generated_test_indices"]
    n_eval = int(split_data["n_eval"]) if "n_eval" in split_data.files else real_train_indices.shape[0]
    split_seed = int(split_data["split_seed"]) if "split_seed" in split_data.files else 987
    test_ratio = float(split_data["test_ratio"]) if "test_ratio" in split_data.files else None

    dt = 1 / 252
    sigma = 1
    alpha_ratio = 0.5
    refit_full_data = True

    def sigma_func(x):
        return sigma

    layer_sizes = [dim, 16, 32, 32, 16, 1]
    batch_size = 256
    learning_rate = 1e-3
    s_max_per = 0.75
    s_max = int(sum((layer_sizes[i] + 1) * layer_sizes[i + 1] for i in range(len(layer_sizes) - 1)) * s_max_per)

    run_id = time.strftime("run_%Y%m%d_%H%M%S")
    run_dir = os.path.join(results_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)

    print("params:", {
        "real_path": REAL_PATH,
        "sbts_path": SBTS_PATH,
        "splits_path": SPLITS_PATH,
        "real_shape": X_real.shape,
        "sbts_shape": X_sbts.shape,
        "dim": dim,
        "n_steps": n_steps,
        "dt": dt,
        "sigma": sigma,
        "n_eval": n_eval,
        "test_ratio": test_ratio,
        "split_seed": split_seed,
        "refit_full_data": refit_full_data,
        "layer_sizes": layer_sizes,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "s_max_per": s_max_per,
        "s_max": s_max,
        "alpha_ratio": alpha_ratio,
    })

    records = []
    accs, d_scores = [], []
    for r in range(n_eval):
        set_seed(split_seed + r)
        real_train = X_real[real_train_indices[r]]
        real_test = X_real[real_test_indices[r]]
        sbts_train = X_sbts[generated_train_indices[r]]
        sbts_test = X_sbts[generated_test_indices[r]]

        b_real = estimate_drift_from_paths(
            X_paths=real_train, layer_sizes=layer_sizes, s_max=s_max, device=device,
            val_ratio=alpha_ratio, patience=20, batch_size=batch_size, lr=learning_rate,
            refit_full_data=refit_full_data, dt=dt,
        )
        b_sbts = estimate_drift_from_paths(
            X_paths=sbts_train, layer_sizes=layer_sizes, s_max=s_max, device=device,
            val_ratio=alpha_ratio, patience=20, batch_size=batch_size, lr=learning_rate,
            refit_full_data=refit_full_data, dt=dt,
        )

        # label 0=real, 1=sbts
        test_paths = np.concatenate([real_test, sbts_test], axis=0)
        labels = np.concatenate([
            np.zeros(len(real_test), dtype=np.int64),
            np.ones(len(sbts_test), dtype=np.int64),
        ])
        preds = []
        for t in range(len(test_paths)):
            F_real = F_estimator_torch(test_paths[t], b_real, sigma_func, dt=dt)
            F_sbts = F_estimator_torch(test_paths[t], b_sbts, sigma_func, dt=dt)
            preds.append(0 if F_real >= F_sbts else 1)
        preds = np.asarray(preds)
        accuracy = float((preds == labels).mean())
        d_score = abs(accuracy - 0.5)
        accs.append(accuracy)
        d_scores.append(d_score)
        records.append({"rep": r, "accuracy": accuracy, "discriminative_score": d_score, "preds": preds, "labels": labels})
        print(f"rep {r}: accuracy={accuracy:.4f}, discriminative_score={d_score:.4f}")

    summary = {
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "discriminative_score_mean": float(np.mean(d_scores)),
        "discriminative_score_std": float(np.std(d_scores)),
        "records": records,
    }
    print(
        f"summary: accuracy={summary['accuracy_mean']:.4f}+/-{summary['accuracy_std']:.4f}, "
        f"discriminative_score={summary['discriminative_score_mean']:.4f}+/-{summary['discriminative_score_std']:.4f}"
    )
    out_path = os.path.join(run_dir, "stock_binary_results.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(summary, f)
    print("saved:", out_path)
    print("end")


if __name__ == "__main__":
    main()
