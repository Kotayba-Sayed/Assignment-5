'''
point cloud data is stored as a 2D matrix
each row has 3 values i.e. the x, y, z value for a point

Project has to be submitted to github in the private folder assigned to you
Readme file should have the numerical values as described in each task
Create a folder to store the images as described in the tasks.

Try to create commits and version for each task.
'''

#%%
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

#%% utility functions
def show_cloud(points_plt):
    ax = plt.axes(projection='3d')
    ax.scatter(points_plt[:, 0], points_plt[:, 1], points_plt[:, 2], s=0.01)
    plt.show()

def show_scatter(x, y):
    plt.scatter(x, y)
    plt.show()

def get_ground_level(pcd, bins=100, save_plot=None, title=""):
    z = np.asarray(pcd)[:, 2].astype(float)
    hist, edges = np.histogram(z, bins=bins)
    idx = int(np.argmax(hist))
    ground = float((edges[idx] + edges[idx + 1]) / 2.0)
    if save_plot is not None:
        centers = (edges[:-1] + edges[1:]) / 2.0
        width = (edges[1] - edges[0])
        plt.figure()
        plt.bar(centers, hist, width=width)
        plt.axvline(ground, linestyle="--")
        plt.title(f"{title}: Height histogram")
        plt.xlabel("Z (m)")
        plt.ylabel("Count")
        Path(save_plot).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_plot, dpi=150, bbox_inches="tight")
        plt.close()
    return ground

def update_readme(readme_path, results, outdir):
    lines = []
    lines.append("# Assignment 5 – Task 1\n")
    lines.append("## Ground level (per dataset)\n")
    for name, g in results.items():
        lines.append(f"- {name}: **{g:.3f}**\n")
    lines.append("\n## Histograms\n")
    for name in results.keys():
        rel = f"{outdir.name}/{name}_histogram.png"
        lines.append(f"![{name} histogram]({rel})\n\n")
    Path(readme_path).write_text("".join(lines), encoding="utf-8")

#%% read data
d1 = Path("dataset1.npy")
d2 = Path("dataset2.npy")
if not d1.exists():
    d1 = Path("/mnt/data/dataset1.npy")
if not d2.exists():
    d2 = Path("/mnt/data/dataset2.npy")
pcd1 = np.load(d1, allow_pickle=True)
pcd2 = np.load(d2, allow_pickle=True)
print("dataset1 shape:", pcd1.shape)
print("dataset2 shape:", pcd2.shape)

RUN_PREVIEW = False
if RUN_PREVIEW:
    show_cloud(pcd1)

#%% Task 1
OUT = Path("outputs")
g1 = get_ground_level(pcd1, bins=100, save_plot=OUT / "dataset1_histogram.png", title="dataset1")
g2 = get_ground_level(pcd2, bins=100, save_plot=OUT / "dataset2_histogram.png", title="dataset2")
results = {"dataset1": g1, "dataset2": g2}
print("\nGround level estimates:")
for k, v in results.items():
    print(f"{k}: {v:.3f} m")

update_readme(Path("README.md"), results, OUT)

# %%
