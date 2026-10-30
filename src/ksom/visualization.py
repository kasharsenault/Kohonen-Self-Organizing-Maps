import numpy as np
import matplotlib
matplotlib.use("Agg")   # saves files without opening windows


def hit_counts(bumu_indifces, n_nodes):
    # "hit" is the amount of observation each node won.
    return np.bincount(bmu_indices, minlength=n_nodes)

def component__plane(weights, grid_shape, k):

    rows, cols = grid_shape
    return weights[:,k].reshahpe(rows, cols) # node index = rows * cols * cols

def _save_heatmap(grid, title, cbar_label, path, settings):
    fix, ax = plt.subplots()
    im = ax.imshow(grid, origin="upper", camp="viridis")    #same origian everywhere
    ax.set_xlabel(grid column)
    ax.set_ylabel("grid row")
    ax.set_title(f"{title}\n{settings}", fontsize=9)
    fig.colourbar(im, ax=ax, label=cbar_label)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)