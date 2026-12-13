#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
import numpy as np
import torch
from ref_official.pertdata import PertData


class PertDataUnifiedV4BPairedCtrl(PertData):
    """
    Minimal patch over official PertData:
    - gene conditions: keep official logic (random ctrl from self.ctrl_adata)
    - drug conditions: if layers['paired_ctrl'] exists, use row-matched paired control as basal X
    """

    def create_cell_graph_dataset(self, split_adata, pert_category, num_samples=1):
        num_de_genes = 20
        adata_ = split_adata[split_adata.obs['condition'] == pert_category]
        if 'rank_genes_groups_cov_all' in adata_.uns:
            de_genes = adata_.uns['rank_genes_groups_cov_all']
            de = True
        else:
            de = False
            num_de_genes = 1

        Xs, ys = [], []

        if pert_category != 'ctrl':
            pert_idx = self.get_pert_idx(pert_category)
            pert_de_category = adata_.obs['condition_name'][0]
            if de:
                de_idx = np.where(adata_.var_names.isin(np.array(de_genes[pert_de_category][:num_de_genes])))[0]
            else:
                de_idx = [-1] * num_de_genes

            is_drug = False
            if 'perturbation_type' in adata_.obs.columns:
                ptypes = adata_.obs['perturbation_type'].astype(str).unique().tolist()
                is_drug = (len(ptypes) == 1 and ptypes[0] == 'drug')

            use_paired_ctrl = is_drug and ('paired_ctrl' in adata_.layers)

            if use_paired_ctrl:
                for i, cell_z in enumerate(adata_.X):
                    c = adata_.layers['paired_ctrl'][i]
                    Xs.append(c)
                    ys.append(cell_z)
            else:
                for cell_z in adata_.X:
                    ctrl_samples = self.ctrl_adata[np.random.randint(0, len(self.ctrl_adata), num_samples), :]
                    for c in ctrl_samples.X:
                        Xs.append(c)
                        ys.append(cell_z)
        else:
            pert_idx = None
            de_idx = [-1] * num_de_genes
            for cell_z in adata_.X:
                Xs.append(cell_z)
                ys.append(cell_z)

        cell_graphs = []
        for X, y in zip(Xs, ys):
            X_arr = X.toarray() if hasattr(X, 'toarray') else np.asarray(X)
            y_arr = y.toarray() if hasattr(y, 'toarray') else np.asarray(y)
            cell_graphs.append(self.create_cell_graph(X_arr, y_arr, de_idx, pert_category, pert_idx))
        return cell_graphs

# === HETEROPERT_UNIFIED_LOAD_NO_GO_FILTER_PATCH_START ===
#
# HeteroPert-DAD unified Gene–Drug loader 修复
#
# 原始 GEARS PertData.load() 会按照官方 Gene GO vocabulary
# 过滤 self.adata。该过滤不适用于包含 Drug nodes 的统一异构图。
#
# 本修复保留原 load() 对本地文件和 cell_graphs.pkl 的加载流程，
# 随后重新读回完整 h5ad，并把 perturbation vocabulary 明确设置为
# unified_nodes.csv 中的 8606 个统一图节点。
#

_v4b_original_load_before_unified_restore = (
    PertDataUnifiedV4BPairedCtrl.load
)


def _v4b_load_keep_full_unified_adata(
    self,
    data_name=None,
    data_path=None,
):
    """
    加载完整 unified dataset，不保留官方 Gene-only GO 过滤结果。

    执行顺序：
        1. 调用原 load()，保留原有本地 cache 加载逻辑；
        2. 重新读取完整 perturb_processed.h5ad；
        3. 设置 8606-node unified perturbation vocabulary；
        4. 审计 h5ad observations 与 cache graphs 数量一致。
    """
    from pathlib import Path as _Path
    import numpy as _np
    import pandas as _pd
    import scanpy as _sc

    # 先执行原来的 loader：
    # 它负责读取 h5ad、加载 data_pyg/cell_graphs.pkl
    # 以及保留原自定义类的其他行为。
    _v4b_original_load_before_unified_restore(
        self,
        data_name=data_name,
        data_path=data_path,
    )

    resolved_data_path = (
        data_path
        if data_path is not None
        else getattr(self, "dataset_path", None)
    )

    if resolved_data_path is None:
        raise RuntimeError(
            "无法确定 unified dataset_path"
        )

    dataset_dir = _Path(
        resolved_data_path
    ).resolve()

    h5ad_path = (
        dataset_dir
        / "perturb_processed.h5ad"
    )

    if not h5ad_path.is_file():
        raise FileNotFoundError(
            h5ad_path
        )

    # ------------------------------------------------------------------
    # 重新恢复完整的 14517 observations。
    # 不使用原始 GEARS Gene-only GO filtering 后的 self.adata。
    # ------------------------------------------------------------------
    full_adata = _sc.read_h5ad(
        str(h5ad_path)
    )

    self.adata = full_adata
    self.dataset_path = str(
        dataset_dir
    )
    self.dataset_name = (
        dataset_dir.name
    )

    if "gene_name" not in self.adata.var.columns:
        raise KeyError(
            "完整 h5ad 的 var 中缺少 gene_name"
        )

    self.gene_names = (
        self.adata.var[
            "gene_name"
        ]
    )

    self.node_map = {
        str(gene): int(i)
        for i, gene in enumerate(
            self.gene_names.astype(str)
        )
    }

    # ------------------------------------------------------------------
    # Unified perturbation vocabulary：
    #
    # data_path:
    #   .../data/rebuild/unified
    #
    # graph nodes:
    #   .../data/graph/unified_nodes.csv
    # ------------------------------------------------------------------
    dataset_local_nodes_path = (
        dataset_dir
        / "unified_nodes.csv"
    )

    fallback_global_nodes_path = (
        dataset_dir.parents[1]
        / "graph"
        / "unified_nodes.csv"
    )

    # Compact 或其他 dataset-specific 节点词表优先。
    # 旧数据目录没有本地节点表时，才回退到全局节点表。
    if dataset_local_nodes_path.is_file():
        unified_nodes_path = dataset_local_nodes_path
        node_vocab_source = "dataset_local"

    elif fallback_global_nodes_path.is_file():
        unified_nodes_path = fallback_global_nodes_path
        node_vocab_source = "global_fallback"

    else:
        raise FileNotFoundError(
            f"找不到 unified node vocabulary；"
            f"dataset-local={dataset_local_nodes_path}；"
            f"global-fallback={fallback_global_nodes_path}"
        )

    print(
        "[UNIFIED_LOAD_PATCH] node vocabulary: "
        f"source={node_vocab_source}, "
        f"path={unified_nodes_path}"
    )

    nodes = _pd.read_csv(
        unified_nodes_path
    )

    required_cols = {
        "node_id",
        "node_name",
        "node_type",
    }

    missing_cols = (
        required_cols
        -
        set(
            nodes.columns
        )
    )

    if missing_cols:
        raise KeyError(
            "unified_nodes.csv 缺少字段："
            f"{sorted(missing_cols)}"
        )

    nodes["node_id"] = _pd.to_numeric(
        nodes["node_id"],
        errors="raise",
    ).astype(int)

    nodes = nodes.sort_values(
        "node_id",
        kind="stable",
    ).reset_index(
        drop=True
    )

    expected_node_ids = _np.arange(
        len(nodes),
        dtype=int,
    )

    if not _np.array_equal(
        nodes["node_id"].to_numpy(),
        expected_node_ids,
    ):
        raise RuntimeError(
            "unified_nodes.csv 的 node_id 必须严格连续："
            "0 ... n_nodes-1"
        )

    if nodes["node_name"].isna().any():
        raise RuntimeError(
            "unified_nodes.csv 存在空 node_name"
        )

    if nodes["node_name"].astype(str).duplicated().any():
        duplicate_names = (
            nodes.loc[
                nodes[
                    "node_name"
                ]
                .astype(str)
                .duplicated(
                    keep=False
                ),
                [
                    "node_id",
                    "node_name",
                    "node_type",
                ],
            ]
            .head(20)
        )

        raise RuntimeError(
            "unified_nodes.csv 的 node_name 不唯一：\n"
            + duplicate_names.to_string(
                index=False
            )
        )

    # pert_names 的数组行号严格等于 unified node_id。
    self.pert_names = (
        nodes[
            "node_name"
        ]
        .astype(str)
        .to_numpy()
    )

    self.node_map_pert = {
        str(name): int(node_id)
        for node_id, name in zip(
            nodes["node_id"],
            nodes["node_name"],
        )
    }

    # 当前 signature-level h5ad 没有显式 ctrl observation；
    # paired control 已存放在 h5ad layer 和 PyG graph.x 中。
    if (
        "condition"
        in self.adata.obs.columns
        and self.adata.obs[
            "condition"
        ]
        .astype(str)
        .eq("ctrl")
        .any()
    ):
        self.ctrl_adata = self.adata[
            self.adata.obs[
                "condition"
            ]
            .astype(str)
            .eq("ctrl")
        ].copy()
    else:
        self.ctrl_adata = self.adata[
            :0,
            :
        ].copy()

    if not hasattr(
        self,
        "dataset_processed",
    ) or self.dataset_processed is None:
        raise RuntimeError(
            "原 loader 没有成功加载 cell_graphs.pkl"
        )

    cache_condition_count = int(
        len(
            self.dataset_processed
        )
    )

    cache_graph_count = int(
        sum(
            len(graphs)
            for graphs
            in self.dataset_processed.values()
        )
    )

    if int(
        self.adata.n_obs
    ) != cache_graph_count:
        raise RuntimeError(
            "恢复完整 h5ad 后仍与 cache 数量不一致："
            f"adata_n_obs={self.adata.n_obs}, "
            f"cache_graphs={cache_graph_count}"
        )

    print(
        "[UNIFIED_LOAD_PATCH] restored full unified adata: "
        f"n_obs={self.adata.n_obs}, "
        f"n_vars={self.adata.n_vars}, "
        f"pert_names={len(self.pert_names)}, "
        f"cache_conditions={cache_condition_count}, "
        f"cache_graphs={cache_graph_count}"
    )

    return None


PertDataUnifiedV4BPairedCtrl.load = (
    _v4b_load_keep_full_unified_adata
)

# === HETEROPERT_UNIFIED_LOAD_NO_GO_FILTER_PATCH_END ===
