# Calculate Bayes classification error and Trajectory-based NN classifier error for every training size.
import os
import argparse
import pickle

import numpy as np
import optuna
from sklearn.model_selection import train_test_split


def F_estimator_np(path, b_func, sigma_func):
    dt = 1 / 100
    X = path[:-1]
    d_X = path[1:] - path[:-1]
    b = b_func(X)
    sig = sigma_func(X)
    sig2 = sig ** 2
    F = ((b / sig2) * d_X - 0.5 * dt * (b ** 2) / sig2)
    return F.sum()


def get_estimator_module(name):
    if name == "fnn":
        import fnn_estimator as est
    elif name == "rnn":
        import rnn_estimator as est
    elif name == "tcn":
        import tcn_estimator as est
    elif name == "transformer":
        import transformer_estimator as est
    else:
        raise ValueError(f"Unknown estimator: {name}")
    return est


def fixed_training_cfg(max_epochs, patience):
    return {
        "lr": 1e-3,
        "wd": 0.0,
        "batch_size": 256,
        "patience": patience,
        "max_epochs": max_epochs,
    }


def sample_cfg(estimator_name, trial, max_epochs, patience=10):
    common = fixed_training_cfg(max_epochs=max_epochs, patience=patience)

    if estimator_name == "fnn":
        hidden_options = {
            "16_32_32_16": (16, 32, 32, 16),
            "16_32_64_32_16": (16, 32, 64, 32, 16),
            "16_32_64_64_32_16": (16, 32, 64, 64, 32, 16),
        }
        hidden_key = trial.suggest_categorical("hidden", list(hidden_options))
        common.update({"hidden": hidden_options[hidden_key]})
    elif estimator_name == "rnn":
        common.update({
            "hidden_size": trial.suggest_categorical("hidden_size", [32, 64]),
            "num_layers": trial.suggest_categorical("num_layers", [3, 4, 5]),
            "dropout": trial.suggest_categorical("dropout", [0.0, 0.1, 0.2]),
        })
    elif estimator_name == "tcn":
        channel_options = {
            "16_16": (16, 16),
            "16_32_16": (16, 32, 16),
            "16_32_32_16": (16, 32, 32, 16),
        }
        channel_key = trial.suggest_categorical("channels", list(channel_options))
        common.update({
            "channels": channel_options[channel_key],
            "kernel_size": trial.suggest_categorical("kernel_size", [3, 5]),
            "dropout": trial.suggest_categorical("dropout", [0.0, 0.1, 0.2]),
        })
    elif estimator_name == "transformer":
        common.update({
            "d_model": trial.suggest_categorical("d_model", [16, 32]),
            "nhead": trial.suggest_categorical("nhead", [2, 4]),
            "num_layers": trial.suggest_categorical("num_layers", [2, 3, 4]),
            "dim_feedforward": trial.suggest_categorical("dim_feedforward", [32, 64, 128]),
            "dropout": trial.suggest_categorical("dropout", [0.0, 0.1, 0.2]),
        })
    else:
        raise ValueError(f"Unknown estimator: {estimator_name}")

    return common


def main():
    parser = argparse.ArgumentParser(description="Run d=1 trajectory-based NN convergence experiments.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--estimator", type=str, default="fnn", choices=["fnn", "rnn", "tcn", "transformer"], help="trajectory-based NN architecture")
    parser.add_argument("--n_rep", type=int, default=50, help="number of replications")
    parser.add_argument("--n_trials", type=int, default=20, help="Optuna trials per training size")
    parser.add_argument("--max_epochs", type=int, default=200, help="maximum training epochs")
    parser.add_argument("--results_dir", type=str, default="./trajectoryNN_d_1", help="directory for {estimator}_nrep_* result files")
    args = parser.parse_args()

    est = get_estimator_module(args.estimator)
    set_seed = est.set_seed
    build_xy_mlp = est.build_xy_mlp
    train_one_config = est.train_one_config
    train_full_config = est.train_full_config
    F_estimator_bayes = F_estimator_np

    theta = 0.2
    alpha = 1

    def b_1(x):
        s = x.sum(axis=-1, keepdims=True) / theta
        phi_val = 2 * s * np.exp(-s ** 2) - 8 * s * np.exp(-2 * s ** 2)
        return -x + phi_val

    def b_2(x):
        s = (x.sum(axis=-1, keepdims=True) + alpha) / theta
        phi_val = 2 * s * np.exp(-s ** 2) - 8 * s * np.exp(-2 * s ** 2)
        return -x + phi_val

    def b_3(x):
        s = (x.sum(axis=-1, keepdims=True) - alpha) / theta
        phi_val = 2 * s * np.exp(-s ** 2) - 8 * s * np.exp(-2 * s ** 2)
        return -x + phi_val

    sigma_func = lambda x: 1

    N_test = 1000
    N_train_set = [2 ** i for i in range(5, 13)]
    val_ratio = 0.5

    dataset_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dataset")
    data_exp = f"dim_1_theta_{theta}_alpha_{alpha}_sigma_1"

    results_dir = args.results_dir
    os.makedirs(results_dir, exist_ok=True)
    exp_name = f"{args.estimator}_nrep_{args.n_rep}"

    print("params:", {"estimator": args.estimator, "n_rep": args.n_rep, "n_trials": args.n_trials, "max_epochs": args.max_epochs, "val_ratio": val_ratio, "N_test": N_test, "N_train_set": N_train_set})

    results = []
    pred_record_bayes_all = []

    for n_rep in range(args.n_rep):
        set_seed(n_rep)
        results_N = []
        pred_record_bayes = [[], [], []]
        error_bayes = [0, 0, 0]

        rep_dir = os.path.join(dataset_root, data_exp, f"rep_{n_rep:03d}")
        with open(os.path.join(rep_dir, "test.pkl"), "rb") as f:
            test = pickle.load(f)

        for i in range(3):
            for t in range(N_test):
                F_1_bayes = F_estimator_bayes(test[i][t], b_1, sigma_func)
                F_2_bayes = F_estimator_bayes(test[i][t], b_2, sigma_func)
                F_3_bayes = F_estimator_bayes(test[i][t], b_3, sigma_func)
                scores_bayes = [F_1_bayes, F_2_bayes, F_3_bayes]
                pred_bayes = scores_bayes.index(max(scores_bayes))
                pred_record_bayes[i].append(pred_bayes)
                if pred_bayes != i:
                    error_bayes[i] += 1

        pred_record_bayes_all.append(pred_record_bayes)
        bayes_path = f"{results_dir}/{exp_name}_bayes.pkl"
        with open(bayes_path, "wb") as f:
            pickle.dump(pred_record_bayes_all, f)

        X_test, y_test = build_xy_mlp(test)
        X_test_raw = X_test.copy()

        for N_train in N_train_set:
            with open(os.path.join(rep_dir, f"train_N{N_train}.pkl"), "rb") as f:
                train = pickle.load(f)

            X_train_all, y_train_all = build_xy_mlp(train)
            mean = X_train_all.mean(axis=0, keepdims=True)
            std = X_train_all.std(axis=0, keepdims=True) + 1e-8
            X_train_all = (X_train_all - mean) / std
            X_test = (X_test_raw - mean) / std

            X_tr, X_val, y_tr, y_val = train_test_split(X_train_all, y_train_all, test_size=val_ratio, random_state=0, stratify=y_train_all)

            sampler = optuna.samplers.TPESampler(seed=0)
            study = optuna.create_study(direction="maximize", sampler=sampler)

            def objective(trial):
                cfg = sample_cfg(args.estimator, trial, max_epochs=args.max_epochs)
                seed = 1000 + trial.number
                set_seed(seed)
                val_acc, _, _ = train_one_config(X_tr, y_tr, X_val, y_val, X_test, y_test, cfg, seed=seed)
                return val_acc

            study.optimize(objective, n_trials=args.n_trials, show_progress_bar=False)
            print("Best val acc:", study.best_value, "Best params:", study.best_params)

            best_cfg = sample_cfg(args.estimator, optuna.trial.FixedTrial(study.best_params), max_epochs=args.max_epochs, patience=20)

            best_val, split_test, _split_model, best_epoch = train_one_config(
                X_tr, y_tr, X_val, y_val, X_test, y_test, best_cfg, seed=9999, return_best_epoch=True)

            refit_epochs = int(best_epoch / (1 - val_ratio))
            refit_epochs = max(1, refit_epochs)
            best_test, final_model = train_full_config(
                X_train_all, y_train_all, X_test, y_test, best_cfg, num_epochs=refit_epochs, seed=9999)
            param_count = sum(p.numel() for p in final_model.parameters())
            print(
                "Validation-selected split model "
                f"val={best_val:.4f} test={split_test:.4f} "
                f"best_epoch={best_epoch} full_refit_epochs={refit_epochs}"
            )
            print(f"Final full-data refit test={best_test:.4f} param_count={param_count}")

            error_est = 1 - best_test
            error_bay = sum(error_bayes) / N_test / 3
            print("n_rep:", n_rep, "N_train:", N_train, "estimator:", round(error_est, 4), "bayes:", round(error_bay, 4))

            results_N.append(error_est)

        results.append(results_N)
        pred_record_all_path = f"{results_dir}/{exp_name}_estimation.pkl"
        with open(pred_record_all_path, "wb") as f:
            pickle.dump(results, f)


if __name__ == "__main__":
    main()
