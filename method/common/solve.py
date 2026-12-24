import torch
from .basis import scale
from .numerics import per_sample_mse


def solve(model, context, base, goal, mask, valid, scales, basis):
    q = base.new_zeros((base.shape[0], basis.count, base.shape[1], 32), requires_grad=True)
    optimizer = torch.optim.Adam([q], lr=0.05)
    best = q.detach().clone()
    best_error = per_sample_mse(base - goal, mask)
    for _ in range(12):
        loss = per_sample_mse(base + model(context, scale(q, scales), mask) - goal, mask).mean()
        (gradient,) = torch.autograd.grad(loss, q)
        if not torch.isfinite(gradient).all():
            break
        q.grad = gradient
        optimizer.step()
        with torch.no_grad():
            q.copy_(basis.project(q, valid))
            error = per_sample_mse(base + model(context, scale(q, scales), mask) - goal, mask)
            better = torch.isfinite(error) & (error < best_error)
            best = torch.where(better[:, None, None, None], q.detach(), best)
            best_error = torch.where(better, error, best_error)
    return best.detach()
