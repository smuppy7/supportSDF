import matplotlib.pyplot as plt
import numpy as np
import torch

from sdfplot import make_grid, plot_sdf_from_vals, closest_point_loss
from sdfex import circle_sdf, square_sdf, star_sdf

##adapted from zoe marshcner
def plot_2d_sdf(function, save=False, domain=None, res=500, N=50):
    name = getattr(function, "__name__", function.__class__.__name__)
    if domain is None:
        domain = [(-2, 2), (-2, 2)]
    X, Y = make_grid(*domain, res=res)
    test_pts = torch.from_numpy(np.stack((X.flatten(), Y.flatten()), 1).astype("float32"))
    pred = function(test_pts)
    if isinstance(pred, torch.Tensor):
        pred_Z = pred.detach().cpu().numpy().reshape(-1)
    else:
        pred_Z = np.asarray(pred).reshape(-1)
    fig, ax = plt.subplots()
    plot_sdf_from_vals(X, Y, pred_Z, ax=ax, N=N, alpha=1)
    loss = closest_point_loss(test_pts, function)
    cpe = loss.mean().item()
    ax.set_title(f"{name}   CPE={cpe:.2e}")
    plt.tight_layout()
    if save:
        plt.savefig(f'./img/{name}.png', bbox_inches='tight', dpi=300, transparent=True)
    plt.show()

def my_circle(P):
    center = torch.tensor([0.0, 0.0], dtype=P.dtype, device=P.device)
    r = 0.6
    return circle_sdf(P, center=center, r=r)

def my_square(P):
    center = torch.tensor([0.0, 0.0], dtype=P.dtype, device=P.device)
    dims = torch.tensor([1.2, 0.8], dtype=P.dtype, device=P.device)  # width/height
    return square_sdf(P, center=center, dims=dims)

if __name__ == "__main__":
    plot_2d_sdf(my_circle)
    plot_2d_sdf(my_square)
