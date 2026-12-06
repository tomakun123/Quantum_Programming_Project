'''
The purpose of this file:
1. Choose the hyperparameters of both models by cross-validation (CV) on the training subset
        - QSVM: scale factor s and regularization C (scale factor affects the range of angles used in the quantum kernel)
        - RBF SVM: regularization C and kernel width gamma

Note: test set is never used so data leakage is avoided, only used in final evaluation

Cross-validation steps:
- training subset is split into k folds
    - each fold take a turn as "validation" part, the rest is "fit" part
    - model is trained on fit parts and scored on validation part
    - CV score of a setting is average validation accuracy over all folds

Note: Preprocess (StandardScaler --> PCA --> MinMaxScaler) the fit folds only, then apply to the validation fold (so validation never influences the preprocessing)

QSVM tuning uses the exact (statevector) kernel:
- noiseless version of the shot kernel taking seconds instead of minutes
'''

from typing import Literal

import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.svm import SVC

from QSVM import feature_map, exact_kernel
from preprocessing import preprocess

# settings to try, Phase 3 setting first (ties keep it)
# s stops at 0.05: below that kernel values differ by about as much as the shot noise
S_GRID = (1.0, 0.5, 0.25, 0.1, 0.05)
C_GRID = (1.0, 0.1, 10.0, 100.0, 1000.0)
GAMMA_GRID: tuple[float | Literal["scale"], ...] = ("scale", 0.01, 0.1, 1.0, 10.0)  # type hint keeps Pylance quiet in SVC(gamma=...)


def cv_splits(y_train, seed):
    # stratified folds: at most 5, never more than the smallest class (~4 malignant at 10 samples)
    n_splits = min(5, int(np.bincount(y_train).min()))
        
    # repeated 3 times because small folds give noisy scores; same seed --> same folds for both models
    folds = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=3, random_state=seed)


    return folds.split(np.zeros(len(y_train)), y_train)


def best_setting(cv_scores): # retrieves best model we found by CV, and its mean CV accuracy
    # highest mean CV accuracy; max() keeps the first one on a tie (the Phase 3 setting)
    best = max(cv_scores, key=lambda setting: np.mean(cv_scores[setting]))

    return best, float(np.mean(cv_scores[best]))


def tune_qsvm(X_train_raw, y_train, n_features, seed):
    fm = feature_map(n_features)
    cv_scores = {(s, C): [] for s in S_GRID for C in C_GRID}

    for fit_idx, val_idx in cv_splits(y_train, seed):
        y_fit, y_val = y_train[fit_idx], y_train[val_idx]

        for s in S_GRID:
            # preprocessing fitted on the fit folds only, then applied to the validation fold
            X_fit, X_val, _ = preprocess(X_train_raw[fit_idx], X_train_raw[val_idx], n_features, s)

            # the kernel only depends on s, not on C --> compute it once and reuse it for every C
            K_fit = exact_kernel(fm, X_fit)
            K_val = exact_kernel(fm, X_val, X_fit)

            for C in C_GRID:
                svm = SVC(kernel="precomputed", C=C).fit(K_fit, y_fit)
                cv_scores[(s, C)].append(np.mean(svm.predict(K_val) == y_val))

    (s, C), cv_acc = best_setting(cv_scores)
    return {"scale": s, "C": C, "cv_acc": cv_acc}


def tune_rbf(X_train_raw, y_train, n_features, seed):
    # same folds as tune_qsvm; features stay in [0, pi] because gamma already sets the kernel width
    cv_scores = {(C, gamma): [] for C in C_GRID for gamma in GAMMA_GRID}

    for fit_idx, val_idx in cv_splits(y_train, seed):
        y_fit, y_val = y_train[fit_idx], y_train[val_idx]
        X_fit, X_val, _ = preprocess(X_train_raw[fit_idx], X_train_raw[val_idx], n_features)

        for C in C_GRID:
            for gamma in GAMMA_GRID:
                svm = SVC(kernel="rbf", C=C, gamma=gamma).fit(X_fit, y_fit) # calling SVC instead of func in QSVM because that would recompute kernel for every gamma, which is slow and unnecessary
                cv_scores[(C, gamma)].append(svm.score(X_val, y_val))

    (C, gamma), cv_acc = best_setting(cv_scores)
    return {"C": C, "gamma": gamma, "cv_acc": cv_acc}
