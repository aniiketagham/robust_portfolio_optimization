import cvxpy as cp
import pandas as pd
import numpy as np

# -----------------------------
# Markowitz Portfolio
# -----------------------------
def markowitz_opt(mu, Sigma, short_allowed=False):
    """
    Classic Markowitz mean-variance optimization.
    """
    n = len(mu)
    w = cp.Variable(n)

    gamma = 0.5  # risk aversion parameter
    ret = mu.values @ w
    risk = cp.quad_form(w, Sigma.values)
    objective = cp.Maximize(ret - gamma * risk)

    # Constraints
    constraints = [cp.sum(w) == 1]
    if not short_allowed:
        constraints.append(w >= 0)

    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.SCS)

    return pd.Series(w.value, index=mu.index)


# -----------------------------
# Ridge Portfolio
# -----------------------------
def ridge_opt(mu, Sigma, alpha=0.1, short_allowed=False):
    """
    Mean-variance optimization with L2 regularization (Ridge).
    """
    n = len(mu)
    w = cp.Variable(n)

    gamma = 0.5
    ret = mu.values @ w
    risk = cp.quad_form(w, Sigma.values)
    ridge_penalty = alpha * cp.sum_squares(w)

    objective = cp.Maximize(ret - gamma * risk - ridge_penalty)

    # Constraints
    constraints = [cp.sum(w) == 1]
    if not short_allowed:
        constraints.append(w >= 0)

    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.SCS)

    return pd.Series(w.value, index=mu.index)


# -----------------------------
# Lasso Portfolio
# -----------------------------
def lasso_opt(mu, Sigma, alpha=0.05, short_allowed=False):
    """
    Mean-variance optimization with L1 regularization (Lasso).
    """
    n = len(mu)
    w = cp.Variable(n)

    gamma = 0.5
    ret = mu.values @ w
    risk = cp.quad_form(w, Sigma.values)
    lasso_penalty = alpha * cp.norm1(w)

    objective = cp.Maximize(ret - gamma * risk - lasso_penalty)

    # Constraints
    constraints = [cp.sum(w) == 1]
    if not short_allowed:
        constraints.append(w >= 0)

    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.SCS)

    return pd.Series(w.value, index=mu.index)
