# We implement the algorithm of Denis et al. (2024).
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import brentq


def generate_bspline_basis(k, K_N, domain):
    x_min, x_max = domain
    knots_main = np.linspace(x_min, x_max, K_N + 1)
    t = np.concatenate(([x_min] * k, knots_main, [x_max] * k))
    n_bases = len(t) - (k + 1)
    basis_funcs = []
    for i in range(n_bases):
        c = np.zeros(n_bases)
        c[i] = 1.0
        basis_funcs.append(BSpline(t, c, k))
    return basis_funcs

def generate_multi_bspline_basis(X_data, d, K_N, k):
    multivar_basis_func = []
    for j in range(d):
        x_j = X_data[:, j]
        B_funcs_j = generate_bspline_basis(k=k, K_N=K_N, domain=(x_j.min(), x_j.max()))
        multivar_basis_func.append(B_funcs_j)
    return multivar_basis_func

def generate_B_matrix(X_data,multivar_basis_func,d):
    dim_func = len(multivar_basis_func[0])
    p = dim_func ** d
    grid = np.indices((dim_func,) * d).reshape(d, -1).T

    B_vals = []
    for j in range(d):
        B_vals_j = np.vstack([bf(X_data[:, j]) for bf in multivar_basis_func[j]]).T  # shape: (N*M, dim_func)
        B_vals.append(B_vals_j)

    B_mat = np.ones((X_data.shape[0], p))
    for j in range(d):
        B_mat *= B_vals[j][:, grid[:, j]]
    return B_mat

def constrained_least_squared(B_mat, Y, radius):
    a_LS, _, rank, _ = np.linalg.lstsq(B_mat, Y, rcond=None)
    if B_mat.shape[1] == rank and np.linalg.norm(a_LS, 2) <= radius:
        # print("invertible and without constraint")
        return a_LS

    def equation(lam):
        a_lamba = np.linalg.solve(B_mat.T @ B_mat + lam * np.eye(B_mat.shape[1]), B_mat.T @ Y)
        return np.linalg.norm(a_lamba,2) ** 2 - radius ** 2

    lam_low = 1e-10
    while equation(lam_low) < 0:
        lam_low /= 2
    lam_high = 1
    while equation(lam_high) > 0:
        lam_high *= 2
    lam_star = brentq(equation, lam_low, lam_high)
    a_final = np.linalg.solve(B_mat.T @ B_mat + lam_star * np.eye(B_mat.shape[1]), B_mat.T @ Y)
    return a_final

def build_estimator(multivar_basis_func, a_hat):
    d = len(multivar_basis_func)
    dim_func = len(multivar_basis_func[0])
    p = dim_func ** d
    grid = np.indices((dim_func,) * d).reshape(d, -1).T  # shape: (p, d), permutation of dim_func ** d

    def b_func(x):
        N = x.shape[0]
        B_final = np.ones((N, p))
        for j in range(d):
            B_vals = np.vstack([bf(x[:, j]) for bf in multivar_basis_func[j]]).T
            B_final *= B_vals[:, grid[:, j]]
        return B_final @ a_hat

    return b_func

def bspline_estimator(X_data, Y_data, N_train, n, K_N_set, k, c):
    d = X_data.shape[1]
    K_N_scores = []
    for K_N in K_N_set:
        multivar_basis_func = generate_multi_bspline_basis(X_data=X_data, d=d, K_N=K_N, k=k)
        B_mat = generate_B_matrix(X_data=X_data, multivar_basis_func=multivar_basis_func, d=d)
        mask = (~np.any(np.abs(X_data) > np.log(N_train), axis=1)).astype(float).reshape(-1, 1)
        B_mat = B_mat * mask
        radius = np.sqrt((K_N + k) * np.log(N_train*3))
        a_hat = constrained_least_squared(B_mat=B_mat, Y=Y_data, radius=radius)
        resid = (Y_data - B_mat @ a_hat).reshape(-1)
        term_fit = (resid @ resid) / (n * N_train)
        term_pen = c * np.log(N_train) * (K_N + k) / N_train
        K_N_scores.append(term_fit + term_pen)

    idx = np.argmin(K_N_scores)
    best_K_N = K_N_set[idx]
    radius = np.sqrt((best_K_N + k) * np.log(N_train*3))

    multivar_basis_func = generate_multi_bspline_basis(X_data=X_data, d=d, K_N=best_K_N, k=k)
    B_mat = generate_B_matrix(X_data=X_data, multivar_basis_func=multivar_basis_func, d=d)
    a_hat = constrained_least_squared(B_mat=B_mat, Y=Y_data, radius=radius)
    b_est = build_estimator(multivar_basis_func=multivar_basis_func, a_hat=a_hat)
    return b_est

def estimate_drift_from_paths_byBspline(X_paths):
    N,n,d = X_paths.shape
    dt = 1/(n-1)
    X_data = X_paths[:, :-1, :].reshape(-1, d)
    Y_data = (X_paths[:, 1:, 0] - X_paths[:, :-1, 0]) / dt
    Y_data = Y_data.reshape(-1, 1)
    best_train_b = bspline_estimator(X_data=X_data, Y_data=Y_data, N_train=N, n = n, K_N_set=[2,4,8,16,32], k=3, c=0.1)
    min_val, max_val = -np.log(N), np.log(N)
    def Bspline_model(x):
        output = np.clip(best_train_b(x),-np.log(N*3),np.log(N*3))
        inside = np.all((x >= min_val) & (x <= max_val), axis=1)
        output = output * inside.astype(float)[:, None]
        return output
    return Bspline_model