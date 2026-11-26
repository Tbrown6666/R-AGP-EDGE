"""
此文件用于存放绘图所需要的函数

"""
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.cm as cm



def plot_groups(coords, groups, save_path=None, label_offset=(6, 6)):
    plt.figure(figsize=(5, 5))

    num_groups = len(groups)
    cmap = cm.get_cmap('Dark2', num_groups)
    coords_arr = np.asarray(coords)

    for idx, group in enumerate(groups):
        group_coords = coords_arr[group]
        color = cmap(idx)
        plt.scatter(group_coords[:, 0], group_coords[:, 1], color=color, label=f'Group {idx}', s=50)

        for i, coord in zip(group, group_coords):
            plt.annotate(
                str(i),
                xy=(coord[0], coord[1]),
                xytext=label_offset,
                textcoords="offset points",
                fontsize=8,
                ha='center',
                va='center'
            )

    plt.xticks(fontsize=8)
    plt.yticks(fontsize=8)
    plt.legend(fontsize=8, loc='center left', bbox_to_anchor=(0.45, 0.3))
    plt.grid(True)
    plt.axis('equal')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_groups_and_edges(coords, groups,chosen_edge=None, show_labels=True):
    """
    绘制城市分组 + 已选边（可选）
    ----------
    coords : np.ndarray
        所有城市的坐标，形状 (N, 2)
    groups : list[list[int]]
        每个 group 对应的全局城市编号
    chosen_edge : list[list[(int,int)]] or list[(int,int)], optional
        若是 list[list]，表示每个 group 内的边；
        若是 list[(int,int)]，表示全局边；
        若为 None，则只绘制 group。
    show_labels : bool
        是否显示城市编号标签。
    """
    plt.figure(figsize=(10, 10))

    colors = ['red', 'blue', 'green', 'purple', 'orange', 'cyan', 'magenta', 'yellow']
    Ncolor = len(colors)

    # --- 绘制每个 group ---
    for idx, group in enumerate(groups):
        group_coords = coords[group]
        plt.scatter(group_coords[:, 0], group_coords[:, 1],
                    color=colors[idx % Ncolor], label=f'Group {idx}', s=45, alpha=0.8)

        if show_labels:
            for i, (x, y) in zip(group, group_coords):
                plt.annotate(
                    str(i),
                    xy=(x, y),
                    xytext=(6, 6),
                    textcoords="offset points",
                    fontsize=14,
                    ha='center',
                    va='center'
                )

    # --- 绘制 chosen_edge ---
    if chosen_edge is not None:
        # 判断 chosen_edge 是全局边列表还是分组列表
        if isinstance(chosen_edge[0], list):
            # 分组边：按组内颜色画
            for g_idx, edges in enumerate(chosen_edge):
                for (u, v) in edges:
                    x1, y1 = coords[u]
                    x2, y2 = coords[v]
                    plt.plot([x1, x2], [y1, y2],
                             color=colors[g_idx % Ncolor],
                             linewidth=1.5, alpha=0.9)
        else:
            # 全局边：统一颜色画
            for (u, v) in chosen_edge:
                x1, y1 = coords[u]
                x2, y2 = coords[v]
                plt.plot([x1, x2], [y1, y2],
                         color='black', linewidth=1.5, alpha=0.8)

    # --- 图形格式 ---
    # plt.title('City Groups and Chosen Edges', fontsize=12)
    plt.xlabel('X ', fontsize=14)
    plt.ylabel('Y ', fontsize=14)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend(fontsize=15)
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig("subTSP.pdf", bbox_inches="tight")
    plt.show()

def plot_edges(coords, chosen_edges, info=None, ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 8))
    xs, ys = coords[:, 0], coords[:, 1]
    ax.scatter(xs, ys, s=20, c="black")
    for idx, (x, y) in enumerate(coords):
        ax.annotate(
            str(idx),
            xy=(x, y),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=14,
            ha='center',
            va='center'
        )

    # 画路径
    for i, j in chosen_edges:
        xa, ya = coords[i]
        xb, yb = coords[j]
        ax.plot([xa, xb], [ya, yb], linewidth=2, alpha=0.9, color="blue")

    # 如果有度信息
    if info and isinstance(info, tuple) and len(info) == 2:
        comps, deg = info
        for i, (x, y) in enumerate(coords):
            ax.text(x - 0.05, y - 0.05, f"d={deg[i]}", fontsize=5, color="crimson")

    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('X', fontsize=14)
    ax.set_ylabel('Y', fontsize=14)
    plt.tight_layout()
    plt.savefig("edges.pdf", bbox_inches="tight")
    return ax  #  返回坐标轴对象


















def main():
    print("This is the plot tool")




if __name__ == "__main__":
    main()
