# Calculate Bayes classification error and B-spline classifier error for every training size.
import numpy as np
import argparse
import pickle
import os
import random
import torch
from bspline_b_estimator import estimate_drift_from_paths_byBspline

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def F_estimator_np(path, b_func, sigma_func): 
    dt = 1 / 100
    X = path[:-1]
    d_X = path[1:] - path[:-1]
    b = b_func(X)
    sig = sigma_func(X)
    sig2 = sig ** 2
    F = ((b / sig2) * d_X - 0.5 * dt * (b ** 2) / sig2)
    return F.sum()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phi_theta", required=False, type=float, default=0.2)
    parser.add_argument("--phi_alpha", required=False, type=float, default=1.0)
    parser.add_argument("--n_rep", type=int, default=50, help="total number of repetitions")
    parser.add_argument("--rep_start", type=int, default=0, help="first replication index (inclusive)")
    parser.add_argument("--rep_end", type=int, default=None, help="last replication index (exclusive); defaults to n_rep")
    args = parser.parse_args()

    rep_end = args.n_rep if args.rep_end is None else args.rep_end
    if not 0 <= args.rep_start < rep_end <= args.n_rep:
        parser.error("replication range must satisfy 0 <= rep_start < rep_end <= n_rep")

    results_dir = './bspline_d_1'
    os.makedirs(results_dir, exist_ok=True)

    phi_theta = args.phi_theta
    phi_alpha = args.phi_alpha
    if args.rep_start == 0 and rep_end == args.n_rep:
        exp_name = 'bspline_phi_theta_{}_alpha_{}_nrep_{}'.format(phi_theta, phi_alpha, args.n_rep)
    else:
        exp_name = 'bspline_phi_theta_{}_alpha_{}_nrep_{}_rep_{:03d}_{:03d}'.format(
            phi_theta, phi_alpha, args.n_rep, args.rep_start, rep_end - 1)

    def b_1(x):
        s = x.sum(axis=-1, keepdims=True) / phi_theta
        phi_val = 2 * s * np.exp(-s ** 2) - 8 * s * np.exp(-2 * s ** 2)
        return -x + phi_val

    def b_2(x):
        s = (x.sum(axis=-1, keepdims=True) + phi_alpha) / phi_theta
        phi_val = 2 * s * np.exp(-s ** 2) - 8 * s * np.exp(-2 * s ** 2)
        return -x + phi_val

    def b_3(x):
        s = (x.sum(axis=-1, keepdims=True) - phi_alpha) / phi_theta
        phi_val = 2 * s * np.exp(-s ** 2) - 8 * s * np.exp(-2 * s ** 2)
        return -x + phi_val

    sigma_func = lambda x: 1

    F_estimator = F_estimator_np
    F_estimator_bayes = F_estimator_np

    N_test = 1000
    N_train_set = [2 ** i for i in range(5, 13)]

    dataset_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dataset")
    data_exp = f"dim_1_theta_{phi_theta}_alpha_{phi_alpha:g}_sigma_1"

    pred_record_all = []
    pred_record_bayes_all = []
    for n_rep in range(args.rep_start, rep_end):
        set_seed(n_rep)
        pred_record_all_rep = []
        pred_record_bayes = [[], [], []]
        error_bayes = [None, 0, 0, 0]

        rep_dir = os.path.join(dataset_root, data_exp, f"rep_{n_rep:03d}")
        with open(os.path.join(rep_dir, "test.pkl"), "rb") as f:
            test = [None] + list(pickle.load(f))

        for i in range(1, 4):
            for t in range(N_test):
                F_1_bayes = F_estimator_bayes(test[i][t], b_1, sigma_func)
                F_2_bayes = F_estimator_bayes(test[i][t], b_2, sigma_func)
                F_3_bayes = F_estimator_bayes(test[i][t], b_3, sigma_func)
                scores_bayes = [F_1_bayes, F_2_bayes, F_3_bayes]
                pred_bayes = scores_bayes.index(max(scores_bayes)) + 1
                pred_record_bayes[i - 1].append(pred_bayes - 1)
                if pred_bayes != i:
                    error_bayes[i] += 1
        pred_record_bayes_all.append(pred_record_bayes)
        bayes_path = f"{results_dir}/{exp_name}_bayes.pkl"
        with open(bayes_path, "wb") as f:
            pickle.dump(pred_record_bayes_all, f)

        for N_train in N_train_set:
            with open(os.path.join(rep_dir, f"train_N{N_train}.pkl"), "rb") as f:
                train = [None] + list(pickle.load(f))

            b1_hat = estimate_drift_from_paths_byBspline(X_paths=train[1])
            b2_hat = estimate_drift_from_paths_byBspline(X_paths=train[2])
            b3_hat = estimate_drift_from_paths_byBspline(X_paths=train[3])

            pred_record = [[], [], []]
            error = [None, 0, 0, 0]

            for i in range(1, 4):
                for t in range(N_test):
                    F_1 = F_estimator(path=test[i][t], b_func=b1_hat, sigma_func=sigma_func)
                    F_2 = F_estimator(path=test[i][t], b_func=b2_hat, sigma_func=sigma_func)
                    F_3 = F_estimator(path=test[i][t], b_func=b3_hat, sigma_func=sigma_func)
                    scores = [F_1, F_2, F_3]
                    pred = scores.index(max(scores)) + 1
                    pred_record[i - 1].append(pred - 1)
                    if pred != i:
                        error[i] += 1

            error1 = sum(error[1:]) / N_test / 3
            error2 = sum(error_bayes[1:]) / N_test / 3

            print("n_rep:", n_rep, "N_train:", N_train, "estimator:", round(error1, 4), "bayes:", round(error2, 4))
            pred_record_all_rep.append(pred_record)

        pred_record_all.append(pred_record_all_rep)
        pred_record_all_path = f"{results_dir}/{exp_name}_estimation.pkl"

        with open(pred_record_all_path, "wb") as f:
            pickle.dump(pred_record_all, f)


if __name__ == "__main__":
    main()
