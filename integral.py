import torch


def riemann_sum(func_values, delta_v):
    # TODO: Replace this placeholder with the Riemann-sum computation.
    return torch.sum(func_values*delta_v)