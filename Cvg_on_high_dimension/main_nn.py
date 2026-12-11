import argparse
import numpy as np
import pickle
import os
import random
import time
import torch
from nn_b_estimator import estimate_drift_from_paths

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

import torch

# Calculate of F_k, define in equation (10) and (11) in the paper by Torch.
def F_estimator_torch(path, b_func, sigma_func, dt=1/100):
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

# Calculate of F_k, define in equation (10) and (11) in the paper by Numpy.
def F_estimator_np(path, b_func, sigma_func, dt=1 / 100):
    X = path[:-1]
    d_X = path[1:] - path[:-1]
    N, _ = X.shape
    b = b_func(X)
    sigma = sigma_func(X)
    sigma_scalar = float(sigma)
    inv_sigma2 = 1.0 / (sigma_scalar * sigma_scalar)
    term1_stepwise = np.sum(b * d_X, axis=1) * inv_sigma2
    term2_stepwise = 0.5 * dt * np.sum(b * b, axis=1) * inv_sigma2
    F = term1_stepwise - term2_stepwise
    return F.sum()

# Simulate paths using the Euler–Maruyama for a drift and diffusion.
def simulate_sde_paths(b_func, sigma_func, d, X0, T, n, N):
    dt = T / n
    X_paths = np.zeros((N, n + 1, d))
    X_paths[:, 0] = X0

    for k in range(n):
        x_current = X_paths[:, k]
        drift = b_func(x_current)
        diffusion = sigma_func(x_current)
        X_paths[:, k + 1] = x_current + drift * dt + np.sqrt(dt) * diffusion * np.random.randn(N, d)

    return X_paths

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dim", required=False, type=int)
    parser.add_argument("--phi_theta", required=False, type=float, default=0.2)
    parser.add_argument("--phi_alpha", required=False, type=float, default=1)
    parser.add_argument("--refit_full_data", action="store_true")
    parser.add_argument("--n_rep", type=int, default=50, help="number of repetitions")
    parser.add_argument("--rep1", type=int, default=0, help="number of repetitions")
    parser.add_argument("--rep2", type=int, default=50, help="number of repetitions")

    args = parser.parse_args()
    results_dir = './NN_d_2_5_10_50'
    os.makedirs(results_dir, exist_ok=True)

    exp_name = 'nn'
    dim = args.dim
    exp_name += "_phi"
    phi_theta = args.phi_theta
    phi_alpha = args.phi_alpha
    alpha_ratio = 0.5
    sigma = 1
    refit_full_data = args.refit_full_data
    T = 1
    n_steps = 100
    rep1 = args.rep1
    rep2 = args.rep2
    dt = T / n_steps
    exp_name += '_theta_{}'.format(phi_theta)
    exp_name += '_alpha_{}'.format(phi_alpha)
    exp_name += '_dim_{}'.format(dim)
    exp_name += '_valratio_{}'.format(alpha_ratio)
    exp_name += '_sigma_{}'.format(sigma)

    # Double-layer potential drifts defined in the equation (21) in the paper
    def b_1(x):
        d = x.shape[-1]
        s = x.sum(axis=-1, keepdims=True) / d / phi_theta
        phi_val = 2 * s * np.exp(-s ** 2) - 8 * s * np.exp(-2 * s ** 2)
        return - x + phi_val
    def b_2(x):
        d = x.shape[-1]
        s = (x.sum(axis=-1, keepdims=True) / d + phi_alpha) / phi_theta
        phi_val = 2 * s * np.exp(-s ** 2) - 8 * s * np.exp(-2 * s ** 2)
        return - x + phi_val
    def b_3(x):
        d = x.shape[-1]
        s = (x.sum(axis=-1, keepdims=True) / d - phi_alpha) / phi_theta
        phi_val = 2 * s * np.exp(-s ** 2) - 8 * s * np.exp(-2 * s ** 2)
        return - x + phi_val
    def sigma_func(x):
        return sigma

    b_func = [b_1, b_2, b_3]
    exp_name += '_nrep_{}_from_{}_to_{}'.format(args.n_rep, rep1, rep2-1)
    run_root = os.path.join(results_dir, exp_name)
    os.makedirs(run_root, exist_ok=True)
    run_id = time.strftime("run_%Y%m%d_%H%M%S")
    run_dir = os.path.join(run_root, run_id)
    os.makedirs(run_dir, exist_ok=True)

    F_estimator = F_estimator_torch # for evaluation of classification error of NN-based plug-in classifier

    # Fixed Neural network architecture inspired by Zhao, Liu, and Hoffmann (2026).
    layer_sizes = [dim,16,32,32,16,1]
    batch_size = 256
    learning_rate = 1e-3
    normalize_xy = False
    s_max_per = 0.75
    s_max = int(sum((layer_sizes[i] + 1) * layer_sizes[i + 1] for i in range(len(layer_sizes) - 1)) * s_max_per)

    F_estimator_bayes = F_estimator_np # for evaluation of bayes classification error

    N_test = 1000 # for each class of sampled path. 3000 paths in total for all three classes.
    N_train_set = [2 ** i for i in range(1, 13)] # for each class of sampled path. *3 in total for all three classes.
    print("params:", {"dim": dim, "phi_theta": phi_theta, "phi_alpha": phi_alpha, "alpha_ratio": alpha_ratio, "sigma": sigma, "refit_full_data": refit_full_data, "T": T, "n_steps": n_steps, "n_rep": args.n_rep, "layer_sizes": layer_sizes, "batch_size": batch_size, "learning_rate": learning_rate, "normalize_xy": normalize_xy, "s_max_per": s_max_per, "s_max": s_max, "N_test": N_test, "N_train_set": N_train_set})
    pred_record_all = []

    # Save train set and test set for other classifier. See ../dataset/README.md.
    dataset_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dataset')
    data_exp = f"dim_{dim}_theta_{phi_theta}_alpha_{phi_alpha}_sigma_{sigma}"
    bayes_path_run = os.path.join(run_dir, f"{exp_name}_bayes.pkl")

    pred_record_bayes_all = []
    for n_rep in range(rep1, rep2):
        set_seed(n_rep) # Fix seed for reproducibility.
        pred_record_all_rep = []
        rep_dir = os.path.join(dataset_root, data_exp, f"rep_{n_rep:03d}")
        os.makedirs(rep_dir, exist_ok=True)
        test = [None] * 3
        for i in range(3):
            test[i] = simulate_sde_paths(b_func=b_func[i], sigma_func=sigma_func, d=dim, X0=np.random.randn(N_test, dim), T=T, n=n_steps, N=N_test)
        with open(os.path.join(rep_dir, "test.pkl"), "wb") as f:
            pickle.dump(test, f)
        pred_record_bayes = [[], [], []]
        # Calculate bayes classification error.
        for i in range(3):
            for t in range(N_test):
                F_1_bayes = F_estimator_bayes(test[i][t], b_1, sigma_func, dt=dt)
                F_2_bayes = F_estimator_bayes(test[i][t], b_2, sigma_func, dt=dt)
                F_3_bayes = F_estimator_bayes(test[i][t], b_3, sigma_func, dt=dt)
                scores_bayes = [F_1_bayes, F_2_bayes, F_3_bayes]
                pred_bayes = scores_bayes.index(max(scores_bayes)) + 1
                pred_record_bayes[i].append(pred_bayes - 1)
        pred_record_bayes_all.append(pred_record_bayes)
        with open(bayes_path_run, "wb") as f:
            pickle.dump(pred_record_bayes_all, f)

        error_bayes = [0, 0, 0]
        for i in range(3):
            error_bayes[i] = sum(pred != i for pred in pred_record_bayes[i])
        error2 = sum(error_bayes) / N_test / 3
        print(f"error_bayes={error2}")

        # For each N, calculate NN-based plug-in classification error.
        for N_train in N_train_set:
            train = [None] * 3
            for i in range(3):
                train[i] = simulate_sde_paths(b_func=b_func[i], sigma_func=sigma_func, d=dim, X0=np.random.randn(N_train, dim), T=T, n=n_steps, N=N_train)
            with open(os.path.join(rep_dir, f"train_N{N_train}.pkl"), "wb") as f:
                pickle.dump(train, f)
            # Drift estimation.
            b1_hat = estimate_drift_from_paths(X_paths=train[0], layer_sizes=layer_sizes, s_max=s_max, device=device)
            b2_hat = estimate_drift_from_paths(X_paths=train[1], layer_sizes=layer_sizes, s_max=s_max, device=device)
            b3_hat = estimate_drift_from_paths(X_paths=train[2], layer_sizes=layer_sizes, s_max=s_max, device=device)

            pred_record = [[], [], []]
            error = [0, 0, 0]
            # Calculate \hat{F}_k, see equation (11) in the paper.
            for i in range(3):
                for t in range(N_test):
                    F_1 = F_estimator(path=test[i][t], b_func=b1_hat, sigma_func=sigma_func, dt=dt)
                    F_2 = F_estimator(path=test[i][t], b_func=b2_hat, sigma_func=sigma_func, dt=dt)
                    F_3 = F_estimator(path=test[i][t], b_func=b3_hat, sigma_func=sigma_func, dt=dt)
                    scores = [F_1, F_2, F_3]
                    pred = scores.index(max(scores))
                    pred_record[i].append(pred)
                    if pred != i:
                        error[i] += 1

            error1 = sum(error) / N_test / 3
            error2 = sum(error_bayes) / N_test / 3
            print("n_rep:", n_rep, "N_train:", N_train, "estimator:", round(error1, 4), "bayes:", round(error2, 4))
            pred_record_all_rep.append(pred_record)

        pred_record_all.append(pred_record_all_rep)
        pred_record_all_path_run = os.path.join(run_dir, f"{exp_name}_estimation.pkl")
        with open(pred_record_all_path_run, "wb") as f:
            pickle.dump(pred_record_all, f)
    print('end')
        
if __name__ == "__main__":
    main()
