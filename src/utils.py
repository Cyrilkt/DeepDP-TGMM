import numpy as np
from scipy.optimize import linear_sum_assignment as linear_assignment


def check_args(args, data_dim):
    # Make sure that the NIW prior's nu is defined correctly
    if args.NIW_prior_nu is None:
        args.NIW_prior_nu = data_dim + 2
    if args.NIW_prior_nu < data_dim + 1:
        raise ValueError(f"--NIW_prior_nu must be at least {data_dim + 1} for dimension {data_dim}")

    # Ensure that there is no evaluation if no labels exist
    if not args.use_labels_for_eval:
        args.evaluate_every_n_epochs = 0

def best_cluster_fit(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim != 1 or y_pred.ndim != 1 or y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("Expected nonempty 1-D label vectors with equal shape")
    for labels in (y_true, y_pred):
        if not np.isfinite(labels).all() or (labels < 0).any() or (labels != labels.astype(np.int64)).any():
            raise ValueError("Labels must be finite nonnegative integer class IDs")
    y_true = y_true.astype(np.int64)
    y_pred = y_pred.astype(np.int64)
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1

    row_ind, col_ind = linear_assignment(w.max() - w)
    best_fit = []
    for i in range(y_pred.size):
        for j in range(len(row_ind)):
            if row_ind[j] == y_pred[i]:
                best_fit.append(col_ind[j])
    return best_fit, row_ind, col_ind, w

def cluster_acc(y_true, y_pred):
    best_fit, row_ind, col_ind, w = best_cluster_fit(y_true, y_pred)
    return w[row_ind, col_ind].sum() * 1.0 / len(y_pred)
