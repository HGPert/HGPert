#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import sys
import json
import pickle
import re
# NO_GATE_FULL_RELATION_GNN: relation messages are propagated without learned sigmoid gates
import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch_geometric.nn import GCNConv


PROJECT_ROOT = str(Path(__file__).resolve().parent / "dependencies")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if str(Path(PROJECT_ROOT) / "scripts") not in sys.path:
    sys.path.insert(0, str(Path(PROJECT_ROOT) / "scripts"))
if str(Path(PROJECT_ROOT) / "ref_official") not in sys.path:
    sys.path.insert(0, str(Path(PROJECT_ROOT) / "ref_official"))

from ref_official.gears import GEARS
from pertdata_unified_v4b_pairedctrl import PertDataUnifiedV4BPairedCtrl
# =========================
# V6F Gene2Vec encoder globals
# For gene nodes:
#   has Gene2Vec -> MLP(Gene2Vec)
#   missing Gene2Vec -> trainable base embedding fallback
# For drug nodes:
#   keep V4C/V5 Morgan MLP and trainable fallback
# =========================
V6_GENE2VEC_MATRIX = None
V6_GENE2VEC_MASK = None
V6_GENE2VEC_DIM = 0
V6_GENE2VEC_MODE = "replace"
V6_GENE2VEC_DROPOUT = 0.0


# =========================
# V5 relation-aware gated graph globals
# These are filled after args/graph loading and consumed by the pert_emb wrapper.
# =========================
V5_REL_GRAPH_DICT = None
V5_REL_GRAPH_LAYERS = 0
V5_GATE_INIT = -3.0
V5_GRAPH_DROPOUT = 0.0




def _json_safe_obj(x):
    """Convert Path/numpy scalar/container objects to JSON-serializable objects."""
    try:
        import numpy as _np
        if isinstance(x, _np.generic):
            return x.item()
        if isinstance(x, _np.ndarray):
            return x.tolist()
    except Exception:
        pass
    from pathlib import Path as _Path
    if isinstance(x, _Path):
        return str(x)
    if isinstance(x, dict):
        return {str(_json_safe_obj(k)): _json_safe_obj(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_json_safe_obj(v) for v in x]
    return x


def _dump_json_safe(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_json_safe_obj(obj), f, ensure_ascii=False, indent=2)


def load_simple_graph(graph_pt: str):
    obj = torch.load(graph_pt, map_location="cpu")

    if isinstance(obj, dict):
        if "edge_index" in obj and "edge_weight" in obj:
            return obj["edge_index"].long(), obj["edge_weight"].float()
        if "coexpress_edge_index" in obj and "coexpress_edge_weight" in obj:
            return obj["coexpress_edge_index"].long(), obj["coexpress_edge_weight"].float()
        if "G_coexpress" in obj and "G_coexpress_weight" in obj:
            return obj["G_coexpress"].long(), obj["G_coexpress_weight"].float()

    if hasattr(obj, "edge_index") and hasattr(obj, "edge_attr"):
        return obj.edge_index.long(), obj.edge_attr.float()

    if hasattr(obj, "edge_index"):
        return obj.edge_index.long(), torch.ones(obj.edge_index.shape[1], dtype=torch.float)

    raise ValueError(f"Cannot parse graph pt: {graph_pt}")


def load_rel_graph(rel_graph_pt: str):
    """Load the unified perturbation graph and aggregate relation edges.

    Important: the uploaded ref_official.GEARS implementation only consumes
    G_go/G_go_weight, not G_go_dict/G_go_weight_dict. Therefore the relation
    dictionary must be converted to one edge_index/edge_weight pair; otherwise
    GEARS silently rebuilds/uses the original GO graph and the unified gene-drug
    graph is not actually used.
    """
    obj = torch.load(rel_graph_pt, map_location="cpu")
    if isinstance(obj, dict) and "relations" in obj:
        rels = obj["relations"]
        edges, weights = [], []
        for rel_name in sorted(rels.keys()):
            e = rels[rel_name]["edge_index"].long()
            w = rels[rel_name].get("edge_weight", None)
            if w is None:
                w = torch.ones(e.shape[1], dtype=torch.float32)
            else:
                w = w.float()
            if e.numel() > 0:
                edges.append(e)
                weights.append(w)
        if not edges:
            raise RuntimeError(f"No edges found in relation graph: {rel_graph_pt}")
        edge_index = torch.cat(edges, dim=1).long()
        edge_weight = torch.cat(weights, dim=0).float()
        print(f"[ALIGNED_GRAPH] loaded unified relation graph: relations={len(rels)}, edges={edge_index.shape[1]}, max_node={int(edge_index.max())}")
        return edge_index, edge_weight

    if isinstance(obj, dict) and "edge_index" in obj:
        edge_index = obj["edge_index"].long()
        edge_weight = obj.get("edge_weight", torch.ones(edge_index.shape[1])).float()
        print(f"[ALIGNED_GRAPH] loaded simple graph: edges={edge_index.shape[1]}, max_node={int(edge_index.max())}")
        return edge_index, edge_weight

    raise ValueError(f"Cannot parse relation graph pt: {rel_graph_pt}")



def load_rel_graph_dict(rel_graph_pt: str):
    """
    V5 relation-aware graph loader.
    Keep each relation separately instead of concatenating all edges.
    Returns:
        rel_dict[rel_name] = {
            "edge_index": LongTensor [2, E],
            "edge_weight": FloatTensor [E]
        }
    """
    obj = torch.load(rel_graph_pt, map_location="cpu")

    if isinstance(obj, dict) and "relations" in obj:
        rels = obj["relations"]
        out = {}

        for rel_name in sorted(rels.keys()):
            rel = rels[rel_name]
            if "edge_index" not in rel:
                continue

            e = rel["edge_index"].long()
            w = rel.get("edge_weight", None)

            if w is None:
                w = torch.ones(e.shape[1], dtype=torch.float32)
            else:
                w = w.float()

            if e.numel() == 0:
                continue

            out[str(rel_name)] = {
                "edge_index": e,
                "edge_weight": w,
            }

        if len(out) == 0:
            raise RuntimeError(f"No valid relation edges found in: {rel_graph_pt}")

        total_edges = sum(v["edge_index"].shape[1] for v in out.values())
        print(f"[V5_REL_GRAPH] loaded relation-aware graph: relations={len(out)}, total_edges={total_edges}")
        for k, v in out.items():
            ew = v["edge_weight"]
            print(
                f"  [REL] {k}: edges={v['edge_index'].shape[1]}, "
                f"w_min={float(ew.min()):.4g}, w_max={float(ew.max()):.4g}, w_mean={float(ew.mean()):.4g}"
            )

        return out

    # fallback: simple graph
    if isinstance(obj, dict) and "edge_index" in obj:
        e = obj["edge_index"].long()
        w = obj.get("edge_weight", torch.ones(e.shape[1])).float()
        print(f"[V5_REL_GRAPH] loaded simple graph as one relation: edges={e.shape[1]}")
        return {
            "merged": {
                "edge_index": e,
                "edge_weight": w,
            }
        }

    raise ValueError(f"Cannot parse relation graph as dict: {rel_graph_pt}")




class V5RelationGatedGraphEncoder(nn.Module):
    """
    Relation-aware gated residual graph encoder.

    For each relation:
        h_rel = GNN_rel(h_raw, edge_index_rel, edge_weight_rel)
    Then:
        h_final = LayerNorm(h_raw + sum h_rel)  # no learned gate

    This avoids mixing all heterogeneous relations into a single homogeneous edge_index.
    """
    def __init__(
        self,
        hidden_dim,
        relation_names,
        num_layers=1,
        init_gate=-3.0,
        dropout=0.0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.relation_names = list(relation_names)
        self.num_layers = int(num_layers)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

        # One small GCN stack per relation.
        self.rel_convs = nn.ModuleDict()
        for rel in self.relation_names:
            layers = nn.ModuleList()
            for _ in range(max(1, self.num_layers)):
                layers.append(GCNConv(hidden_dim, hidden_dim, add_self_loops=False))
            self.rel_convs[rel] = layers

        # Learnable relation gates. Initialized small to avoid early over-smoothing.
        self.raw_gates = nn.ParameterDict({
            rel: nn.Parameter(torch.tensor(float(init_gate)))
            for rel in self.relation_names
        })

    def forward(self, x, rel_graph_dict):
        if rel_graph_dict is None or len(rel_graph_dict) == 0 or self.num_layers <= 0:
            return x

        out = x

        gate_info = {}

        for rel in self.relation_names:
            if rel not in rel_graph_dict:
                continue

            edge_index = rel_graph_dict[rel]["edge_index"].to(x.device)
            edge_weight = rel_graph_dict[rel].get("edge_weight", None)
            if edge_weight is not None:
                edge_weight = edge_weight.to(x.device)

            h = x
            for conv in self.rel_convs[rel]:
                try:
                    h = conv(h, edge_index, edge_weight=edge_weight)
                except TypeError:
                    h = conv(h, edge_index)
                h = F.relu(h)
                h = self.dropout(h)

            gate = torch.sigmoid(self.raw_gates[rel])
            out = out + h  # NO_GATE_FULL_RELATION_GNN
            gate_info[rel] = float(gate.detach().cpu())

        out = self.norm(out)

        # Save latest gates for logging/debugging.
        self.latest_gate_info = gate_info

        return out

    def get_gate_info(self):
        info = {}
        for rel in self.relation_names:
            info[rel] = float(torch.sigmoid(self.raw_gates[rel]).detach().cpu())
        return info



def batch_to_device(batch, device):
    try:
        return batch.to(device)
    except Exception:
        for k, v in batch.__dict__.items():
            if torch.is_tensor(v):
                setattr(batch, k, v.to(device))
        return batch


def to_sample_gene_matrix(t, num_genes: int, name: str):
    if isinstance(t, tuple):
        t = t[0]

    if not torch.is_tensor(t):
        t = torch.as_tensor(t)

    if t.dim() == 1:
        if t.numel() % num_genes != 0:
            raise ValueError(f"{name} numel={t.numel()} cannot reshape by num_genes={num_genes}")
        return t.reshape(-1, num_genes)

    if t.dim() == 2:
        if t.shape[1] == num_genes:
            return t
        if t.numel() % num_genes == 0:
            return t.reshape(-1, num_genes)
        raise ValueError(f"{name} shape={tuple(t.shape)} cannot reshape by num_genes={num_genes}")

    if t.numel() % num_genes == 0:
        return t.reshape(-1, num_genes)

    raise ValueError(f"{name} shape={tuple(t.shape)} cannot reshape by num_genes={num_genes}")


def get_conditions_from_batch(batch) -> List[str]:
    for attr in ["pert", "condition", "condition_name"]:
        if hasattr(batch, attr):
            x = getattr(batch, attr)
            if isinstance(x, (list, tuple)):
                return [str(v) for v in x]
            if isinstance(x, np.ndarray):
                return [str(v) for v in x.tolist()]
            if torch.is_tensor(x):
                return [str(v) for v in x.detach().cpu().numpy().tolist()]
    return []


def load_drug_names(unified_nodes_csv: str):
    df = pd.read_csv(unified_nodes_csv)
    return set(
        df.loc[df["node_type"].astype(str) == "drug", "node_name"].astype(str).tolist()
    )



def v4c_norm_key(x):
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass
    return str(x).strip().lower()


def v4c_load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def v4c_add_alias(alias, a, b):
    a = v4c_norm_key(a)
    b = v4c_norm_key(b)
    if not a or not b or a == b:
        return
    alias.setdefault(a, set()).add(b)
    alias.setdefault(b, set()).add(a)


def v4c_candidate_keys_from_pert_name(name):
    """Return robust possible drug keys for a GEARS perturbation name.

    Important: GEARS pert_list may store drug perturbations as:
      BRD-A00077618+ctrl
      A375_BRD-A00077618+ctrl_1+1
      drug_0
      CMAP-PRISM-1B-NR+ctrl
    The old code only tried exact names, so Morgan matched 0 rows after fixing
    delta_expr_index. This function also extracts embedded BRD/CMAP/drug_N tokens.
    """
    raw = "" if name is None else str(name)
    s = v4c_norm_key(raw)
    keys = set()

    if not s:
        return keys

    keys.add(s)

    for suffix in ["+ctrl", "+control", "+dmso"]:
        if suffix in s:
            keys.add(s.replace(suffix, ""))

    if "+" in s:
        for part in s.split("+"):
            part = v4c_norm_key(part)
            if part and part not in ["ctrl", "control", "dmso"]:
                keys.add(part)

    # Extract drug IDs embedded inside condition_name, e.g. A375_BRD-xxxx+ctrl_1+1.
    raw_low = raw.lower()
    for m in re.finditer(r"brd-[a-z0-9]+", raw_low):
        keys.add(v4c_norm_key(m.group(0)))
    for m in re.finditer(r"cmap-prism-[a-z0-9_-]+", raw_low):
        token = m.group(0).split("+ctrl")[0].split("_")[0]
        keys.add(v4c_norm_key(token))
    for m in re.finditer(r"drug[_-]\d+", raw_low):
        keys.add(v4c_norm_key(m.group(0)))

    # If the name has A375_..._1+1 form, also try the middle token before +ctrl.
    if "_" in s:
        for part in s.split("_"):
            part = v4c_norm_key(part)
            if part and part not in ["a375", "ctrl", "control", "dmso", "1+1"]:
                keys.add(part.replace("+ctrl", ""))

    return {k for k in keys if k and k not in ["ctrl", "control", "dmso", "a375"]}


def v4c_dict_to_name_list(d, n):
    if not isinstance(d, dict):
        return None

    try:
        vals = list(d.values())
        if len(d) == n and all(isinstance(v, (int, np.integer)) for v in vals):
            arr = [None] * n
            ok = True
            for k, v in d.items():
                v = int(v)
                if v < 0 or v >= n:
                    ok = False
                    break
                arr[v] = str(k)
            if ok and all(x is not None for x in arr):
                return arr
    except Exception:
        pass

    try:
        keys = list(d.keys())
        if len(d) == n and all(str(k).isdigit() for k in keys):
            arr = [None] * n
            ok = True
            for k, v in d.items():
                idx = int(k)
                if idx < 0 or idx >= n:
                    ok = False
                    break
                arr[idx] = str(v)
            if ok and all(x is not None for x in arr):
                return arr
    except Exception:
        pass

    return None


def v4c_seq_to_name_list(x, n):
    if isinstance(x, (list, tuple)) and len(x) == n:
        return [str(v) for v in x]

    try:
        if isinstance(x, np.ndarray) and len(x) == n:
            return [str(v) for v in x.tolist()]
    except Exception:
        pass

    return None


def v4c_find_pert_names(model, gears_obj, pert_data, config, n):
    def check(label, v):
        arr = v4c_seq_to_name_list(v, n)
        if arr is not None:
            print("[V4C] found perturbation names from", label)
            return arr

        arr = v4c_dict_to_name_list(v, n)
        if arr is not None:
            print("[V4C] found perturbation names from", label)
            return arr

        return None

    if isinstance(config, dict):
        preferred_keys = [
            "pert2idx", "pert_name2idx", "condition2idx", "cond2idx",
            "pert_names", "pert_list", "conditions", "condition_names",
        ]

        for key in preferred_keys:
            if key in config:
                arr = check(f"config[{key}]", config[key])
                if arr is not None:
                    return arr

        for key, val in config.items():
            arr = check(f"config[{key}]", val)
            if arr is not None:
                return arr

    attr_names = [
        "pert2idx", "pert_name2idx", "condition2idx", "cond2idx",
        "pert_names", "pert_list", "perts", "all_perts",
        "conditions", "condition_names", "condition_list",
    ]

    for obj_label, obj in [
        ("model", model),
        ("gears", gears_obj),
        ("pert_data", pert_data),
    ]:
        for attr in attr_names:
            if hasattr(obj, attr):
                arr = check(f"{obj_label}.{attr}", getattr(obj, attr))
                if arr is not None:
                    return arr

        try:
            d = vars(obj)
        except Exception:
            d = {}

        for key, val in d.items():
            arr = check(f"{obj_label}.__dict__[{key}]", val)
            if arr is not None:
                return arr

    try:
        if hasattr(pert_data, "adata"):
            for key, val in pert_data.adata.uns.items():
                arr = check(f"adata.uns[{key}]", val)
                if arr is not None:
                    return arr
    except Exception:
        pass

    print("[V4C][DEBUG] Cannot find perturbation names with length", n)
    print("[V4C][DEBUG] config keys:", list(config.keys()) if isinstance(config, dict) else type(config))

    for obj_label, obj in [("model", model), ("gears", gears_obj), ("pert_data", pert_data)]:
        try:
            print(f"[V4C][DEBUG] {obj_label} attrs:", sorted(list(vars(obj).keys()))[:120])
        except Exception:
            pass

    raise RuntimeError(
        f"Cannot find perturbation name list with length {n}. "
        "需要根据上面的 DEBUG 信息定位 pert_emb 的名称索引。"
    )


def v4c_build_valid_drug_keys(unified_nodes_csv):
    """
    Build strict drug vocabulary from unified_nodes.csv and graph alias jsons.

    Only these keys are allowed to receive Morgan features.
    This prevents gene symbols such as A1BG / AAK1 / AAMP from being wrongly matched to drug_idx=0.
    """
    valid = set()

    def add(x):
        x = v4c_norm_key(x)
        if x and x not in ["nan", "none", "ctrl", "control", "dmso"]:
            valid.add(x)
            for y in v4c_candidate_keys_from_pert_name(x):
                yy = v4c_norm_key(y)
                if yy:
                    valid.add(yy)

    unified_nodes_csv = Path(unified_nodes_csv)

    if unified_nodes_csv.exists():
        nodes = pd.read_csv(unified_nodes_csv)

        if "node_type" in nodes.columns:
            drug_nodes = nodes[nodes["node_type"].astype(str).str.lower().eq("drug")].copy()
        elif "type" in nodes.columns:
            drug_nodes = nodes[nodes["type"].astype(str).str.lower().eq("drug")].copy()
        else:
            drug_nodes = nodes.iloc[0:0].copy()

        for col in [
            "node_id", "node_name", "display_name", "brd_id",
            "pert_iname", "pert_id", "cmap_name", "compound_aliases"
        ]:
            if col in drug_nodes.columns:
                for v in drug_nodes[col].dropna().astype(str).tolist():
                    for x in str(v).replace(";", "|").split("|"):
                        add(x)

    graph_dir = unified_nodes_csv.parent

    for jp in [
        graph_dir / "drug_id_to_pert_iname.json",
        graph_dir / "pert_iname_to_drug_id.json",
        graph_dir / "drug_node_display_name.json",
    ]:
        if jp.exists():
            obj = v4c_load_json(jp)

            for k, v in obj.items():
                add(k)

                if isinstance(v, list):
                    for vv in v:
                        add(vv)
                elif isinstance(v, dict):
                    for vv in v.values():
                        add(vv)
                else:
                    add(v)

    print("[V4C] valid drug key count:", len(valid))

    if len(valid) == 0:
        raise RuntimeError(
            "valid drug key 为空。请检查 unified_nodes_csv 是否正确，"
            "以及 unified_nodes.csv 中是否存在 node_type == drug 的节点。"
        )

    return valid






def v4c_tokenize_drug_keys(x):
    """兼容旧 split 代码：把一个药物名字字段拆成候选 token。"""
    s = _norm_name(x)
    if not s or s.lower() in {"nan", "none", "<empty>", "-1"}:
        return []
    parts = re.split(r"[|;,]+", s)
    out = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        out.append(part)
        base = _strip_ctrl_suffix(part)
        if base and base != part:
            out.append(base)
        if base:
            out.append(base + "+ctrl")
    return list(dict.fromkeys(out))


def _embedding_candidates(model):
    """只用于打印诊断。fixed9 不再把 Morgan 硬塞进 GEARS pert_emb。"""
    cands = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Embedding):
            cands.append((name, tuple(module.weight.shape)))
    return cands


def _norm_name(x):
    if x is None:
        return ""
    try:
        if isinstance(x, float) and np.isnan(x):
            return ""
    except Exception:
        pass
    return str(x).strip()


def _norm_key(x):
    s = _norm_name(x)
    s = s.replace("：", ":").strip().lower()
    s = re.sub(r"\s+", "", s)
    return s


def _strip_ctrl_suffix(x):
    s = _norm_name(x)
    for suf in ["+ctrl", "_ctrl", "-ctrl"]:
        if s.lower().endswith(suf):
            return s[: -len(suf)]
    return s


def _morgan_files(v4c_dir):
    d = Path(v4c_dir)
    candidates = [
        d / "v4c_all_node_morgan_raw.npy",   # 正确：node_id 行号对应 Morgan 指纹
        d / "v4c_drug_feature.npy",          # 旧名字，兼容
        d / "v4c_morgan_raw.npy",            # 兼容
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "没有找到 Morgan 特征文件。请确认 --v4c_dir 下至少有 v4c_all_node_morgan_raw.npy；"
        f"当前检查目录: {d}"
    )


def _sample_table_file(v4c_dir):
    d = Path(v4c_dir)
    candidates = [
        d / "v4c_sample_table_nodefixed_step66_drugaligned.csv",
        d / "v4c_sample_table_nodefixed_step66.csv",
        d / "v4c_sample_table.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "没有找到 v4c sample table。请确认 --v4c_dir 下有 v4c_sample_table_nodefixed_step66.csv 或 *_drugaligned.csv。"
    )


def v4c_read_preferred_sample_table(v4c_dir):
    p = _sample_table_file(v4c_dir)
    return p, pd.read_csv(p)

def _resolve_sample_morgan_row(row, morgan_nrow):
    """优先使用 drug_node_id，因为 v4c_all_node_morgan_raw.npy 是按 unified node_id 排列的。"""
    cand_cols = [
        "drug_node_id",
        "matched_graph_drug",
        "drug_node_morgan_drug_idx",
        "drug_idx",
        "sample_index",
    ]
    for c in cand_cols:
        if c not in row.index:
            continue
        try:
            v = row[c]
            if pd.isna(v):
                continue
            iv = int(v)
            if 0 <= iv < morgan_nrow:
                return iv, c
        except Exception:
            continue
    return -1, ""


def _condition_aliases_from_row(row):
    aliases = []
    for c in [
        "condition",
        "condition_name",
        "resolved_condition",
        "drug_pert_iname_raw",
        "raw_drug_keys",
        "canonical_drug_key",
        "drug_node_name",
        "matched_graph_keys",
    ]:
        if c in row.index:
            val = _norm_name(row.get(c, ""))
            if val:
                aliases.append(val)
                base = _strip_ctrl_suffix(val)
                if base and base != val:
                    aliases.append(base)
                if base:
                    aliases.append(base + "+ctrl")
    if "drug_node_id" in row.index:
        try:
            aliases.append(f"drug_node_id:{int(row['drug_node_id'])}")
        except Exception:
            pass
    if "drug_sample_idx" in row.index:
        try:
            aliases.append(f"drug_sample_idx:{int(row['drug_sample_idx'])}")
        except Exception:
            pass
    if "sample_index" in row.index:
        try:
            aliases.append(f"drug_sample_idx:{int(row['sample_index'])}")
        except Exception:
            pass
    out = []
    seen = set()
    for a in aliases:
        k = _norm_key(a)
        if k and k not in seen:
            out.append(a)
            seen.add(k)
    return out


def build_condition_morgan_map(v4c_dir):
    """
    fixed9 的核心：
    不再按 GEARS pert_emb 名字匹配药物，因为 GEARS pert_emb 主要是基因扰动词表，药物名通常不在里面。
    这里直接按 sample table 的 condition / drug_pert_iname_raw / raw_drug_keys 建立：
        batch condition -> Morgan 指纹
    """
    v4c_dir = Path(v4c_dir)
    sample_path = _sample_table_file(v4c_dir)
    morgan_path = _morgan_files(v4c_dir)

    sample = pd.read_csv(sample_path)
    morgan = np.load(morgan_path)
    if morgan.ndim != 2:
        raise RuntimeError(f"Morgan 文件必须是二维矩阵，实际 shape={morgan.shape}: {morgan_path}")

    rows = []
    cond_to_fp = {}
    valid_count = 0

    for i, row in sample.iterrows():
        midx, midx_source = _resolve_sample_morgan_row(row, morgan.shape[0])
        if midx < 0:
            rows.append({"sample_i": i, "status": "no_morgan_row", "morgan_row": -1})
            continue
        fp = np.asarray(morgan[midx], dtype=np.float32)
        if fp.ndim != 1 or fp.size != morgan.shape[1] or (not np.isfinite(fp).all()):
            rows.append({"sample_i": i, "status": "bad_fp", "morgan_row": midx})
            continue
        if float(np.abs(fp).sum()) <= 0:
            rows.append({"sample_i": i, "status": "zero_fp", "morgan_row": midx})
            continue

        aliases = _condition_aliases_from_row(row)
        if not aliases:
            rows.append({"sample_i": i, "status": "no_alias", "morgan_row": midx})
            continue

        rec = {
            "sample_i": int(i),
            "status": "ok",
            "morgan_row": int(midx),
            "morgan_row_source": midx_source,
            "fp_sum": float(fp.sum()),
            "fp_abs_sum": float(np.abs(fp).sum()),
            "first_alias": aliases[0],
            "aliases": "|".join(aliases[:30]),
            "condition": _norm_name(row.get("condition", "")),
            "drug_pert_iname_raw": _norm_name(row.get("drug_pert_iname_raw", "")),
            "raw_drug_keys": _norm_name(row.get("raw_drug_keys", "")),
            "canonical_drug_key": _norm_name(row.get("canonical_drug_key", "")),
            "drug_node_id": int(row["drug_node_id"]) if "drug_node_id" in sample.columns and pd.notna(row.get("drug_node_id")) else -1,
        }
        rows.append(rec)
        valid_count += 1
        for a in aliases:
            k = _norm_key(a)
            if k not in cond_to_fp:
                cond_to_fp[k] = fp

    debug_df = pd.DataFrame(rows)
    debug_csv = v4c_dir / "debug_pert_morgan_alignment.csv"
    matched_csv = v4c_dir / "v4c_morgan_matched_pert_emb_rows.csv"
    debug_df.to_csv(debug_csv, index=False)
    ok_df = debug_df[debug_df["status"].eq("ok")] if "status" in debug_df.columns else debug_df.iloc[:0]
    ok_df.to_csv(matched_csv, index=False)

    print(f"[V4C] Morgan feature file: {morgan_path}")
    print(f"[V4C] Morgan feature mode: fixed13_existing_unified_drug_nodes")
    print(f"[V4C] Morgan feature shape: {tuple(morgan.shape)}")
    print(f"[V4C] sample table: {sample_path}")
    print(f"[V4C] sample rows: {len(sample)}")
    print(f"[V4C] valid sample rows with Morgan row: {valid_count} / {len(sample)}")
    print(f"[V4C] condition alias count: {len(cond_to_fp)}")
    print(f"[V4C] debug alignment csv: {debug_csv}")
    print(f"[V4C] matched csv: {matched_csv}")

    if valid_count == 0 or len(cond_to_fp) == 0:
        raise RuntimeError(
            "没有从 sample table 建立任何 condition->Morgan 映射。请检查 v4c_sample_table 的 drug_node_id 和 Morgan npy。"
        )
    return cond_to_fp, int(morgan.shape[1]), sample_path, morgan_path, debug_csv, matched_csv, valid_count


def _extract_batch_conditions_for_morgan(batch, n_sample):
    conds = get_conditions_from_batch(batch)
    if len(conds) == n_sample:
        return conds
    for attr in ["condition", "conditions", "pert", "perturbation", "drug_name"]:
        if hasattr(batch, attr):
            v = getattr(batch, attr)
            if isinstance(v, (list, tuple, np.ndarray, pd.Series)) and len(v) == n_sample:
                return [_norm_name(x) for x in v]
    return [""] * n_sample





def _read_gears_pert_vocab_csv(v4c_dir=None, out_dir=None):
    """Find gears_pert_emb_vocab.csv from common repair/audit locations."""
    candidates = []
    for base in [out_dir, v4c_dir, PROJECT_ROOT]:
        if not base:
            continue
        b = Path(base)
        candidates.extend([
            b / "gears_pert_emb_vocab.csv",
            b / "diag" / "gears_pert_emb_vocab.csv",
            b / "check_unified_nodes_vs_gears_pert_emb_alignment" / "gears_pert_emb_vocab.csv",
            b / "results" / "HeteroPert-DAD" / "check_unified_nodes_vs_gears_pert_emb_alignment" / "gears_pert_emb_vocab.csv",
        ])
    # Also search project results once; this is cheap enough and avoids path mistakes.
    for root in [Path(PROJECT_ROOT) / "results" / "HeteroPert-DAD", Path(PROJECT_ROOT)]:
        if root.exists():
            try:
                candidates.extend(root.rglob("gears_pert_emb_vocab.csv"))
            except Exception:
                pass
    seen = set()
    for p in candidates:
        p = Path(p)
        if str(p) in seen:
            continue
        seen.add(str(p))
        if p.exists():
            df = pd.read_csv(p)
            if {"pert_emb_row", "pert_name"}.issubset(df.columns):
                print(f"[ALIGNED] using GEARS pert vocab: {p}")
                return p, df
    raise FileNotFoundError(
        "Cannot find gears_pert_emb_vocab.csv. Put it in --v4c_dir, --out_dir, "
        "or results/HeteroPert-DAD/check_unified_nodes_vs_gears_pert_emb_alignment."
    )


class AlignedMorganPertEmbedding(nn.Module):
    """Aligned perturbation embedding with optional Morgan override for drug rows.

    Rows 0..n_unified-1 are exactly unified_nodes.csv rows. Rows after that are
    original GEARS perturbations that were not present in unified_nodes.csv.
    Gene rows are copied by semantic name from the original GEARS pert_emb.
    Drug rows with nonzero Morgan fingerprints are produced by MorganEncoder.
    Drug rows without Morgan keep their own trainable aligned embedding.
    """
    def __init__(self, aligned_base_emb, morgan_matrix, morgan_valid_node_ids, hidden=256, dropout=0.1):
        super().__init__()
        self.base_emb = aligned_base_emb
        self.num_embeddings = int(aligned_base_emb.num_embeddings)
        self.embedding_dim = int(aligned_base_emb.embedding_dim)

        morgan_matrix = np.asarray(morgan_matrix, dtype=np.float32)
        self.register_buffer("morgan_matrix", torch.as_tensor(morgan_matrix, dtype=torch.float32))
        fp_dim = int(morgan_matrix.shape[1])
        self.morgan_encoder = nn.Sequential(
            nn.Linear(fp_dim, int(hidden)),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden), self.embedding_dim),
        )
        drug_mask = torch.zeros(self.num_embeddings, dtype=torch.bool)
        valid = []
        for x in morgan_valid_node_ids:
            i = int(x)
            if 0 <= i < self.num_embeddings and 0 <= i < morgan_matrix.shape[0]:
                fp = morgan_matrix[i]
                if np.isfinite(fp).all() and float(np.abs(fp).sum()) > 0:
                    valid.append(i)
        if valid:
            drug_mask[torch.as_tensor(valid, dtype=torch.long)] = True
        self.register_buffer("drug_mask", drug_mask)
        self.valid_drug_node_ids = [int(x) for x in valid]

        # V5 relation-aware gated graph encoder.
        # It is activated only when V5_REL_GRAPH_DICT is filled and V5_REL_GRAPH_LAYERS > 0.
        self.rel_graph_dict = globals().get("V5_REL_GRAPH_DICT", None)
        self.v5_rel_gnn = None
        self.v5_graph_layers = int(globals().get("V5_REL_GRAPH_LAYERS", 0) or 0)

        if self.rel_graph_dict is not None and self.v5_graph_layers > 0:
            rel_names = list(self.rel_graph_dict.keys())
            self.v5_rel_gnn = V5RelationGatedGraphEncoder(
                hidden_dim=self.embedding_dim,
                relation_names=rel_names,
                num_layers=self.v5_graph_layers,
                init_gate=float(globals().get("V5_GATE_INIT", -3.0)),
                dropout=float(globals().get("V5_GRAPH_DROPOUT", 0.0)),
            )
            print(f"[V5] Installed relation-aware gated pert_emb: relations={rel_names}, layers={self.v5_graph_layers}")
            print(f"[V5] Initial relation gates: {self.v5_rel_gnn.get_gate_info()}")
        else:
            print("[V5] relation-aware gated pert_emb disabled; using raw aligned/Morgan pert_emb.")

        # V6F Gene2Vec gene encoder.
        # Gene nodes with Gene2Vec:
        #   replace mode: raw_gene = MLP(Gene2Vec)
        #   add mode: raw_gene = base_emb + MLP(Gene2Vec)
        # Gene nodes without Gene2Vec:
        #   raw_gene = trainable base_emb fallback.
        self.gene2vec_matrix = globals().get("V6_GENE2VEC_MATRIX", None)
        self.gene2vec_mask = globals().get("V6_GENE2VEC_MASK", None)
        self.gene2vec_mode = str(globals().get("V6_GENE2VEC_MODE", "replace"))
        self.v6_gene2vec_encoder = None

        gene2vec_dim = int(globals().get("V6_GENE2VEC_DIM", 0) or 0)
        if self.gene2vec_matrix is not None and gene2vec_dim > 0:
            self.v6_gene2vec_encoder = nn.Sequential(
                nn.LayerNorm(gene2vec_dim),
                nn.Linear(gene2vec_dim, self.embedding_dim),
                nn.ReLU(),
                nn.Dropout(float(globals().get("V6_GENE2VEC_DROPOUT", 0.0))),
                nn.Linear(self.embedding_dim, self.embedding_dim),
            )
            print(f"[V6F] Installed Gene2Vec gene encoder: dim={gene2vec_dim}, mode={self.gene2vec_mode}")
        else:
            print("[V6F] Gene2Vec gene encoder disabled.")

    @property
    def weight(self):
        idx = torch.arange(self.num_embeddings, device=self.base_emb.weight.device)
        return self.forward(idx)

    def _raw_forward(self, idx):
        """
        Raw aligned perturbation embedding before relation graph propagation.

        Gene nodes:
            Gene2Vec available -> MLP(Gene2Vec) in replace/add mode
            Gene2Vec missing   -> trainable base embedding fallback

        Drug nodes:
            Morgan available   -> MLP(Morgan)
            Morgan missing     -> trainable base embedding fallback
        """
        idx = torch.as_tensor(idx, device=self.base_emb.weight.device, dtype=torch.long)
        original_shape = idx.shape
        flat = idx.reshape(-1)

        out = self.base_emb(flat)
        in_range = (flat >= 0) & (flat < self.num_embeddings)

        # 1) Drug Morgan override
        use_morgan = torch.zeros_like(in_range, dtype=torch.bool)
        if in_range.any():
            use_morgan[in_range] = self.drug_mask[flat[in_range]]

        if use_morgan.any():
            local = flat[use_morgan]
            fp = self.morgan_matrix[local].to(
                device=self.base_emb.weight.device,
                dtype=self.base_emb.weight.dtype,
            )
            out[use_morgan] = self.morgan_encoder(fp)

        # 2) Gene2Vec override for gene nodes with available Gene2Vec features
        use_gene2vec = torch.zeros_like(in_range, dtype=torch.bool)
        if (
            self.v6_gene2vec_encoder is not None
            and self.gene2vec_matrix is not None
            and in_range.any()
        ):
            feat_n = int(self.gene2vec_matrix.shape[0])

            # Gene2Vec matrix/mask is aligned to unified_nodes prefix.
            in_feat_range = in_range & (flat < feat_n)

            # Exclude Morgan drug rows; Gene2Vec mask should further restrict to genes.
            not_morgan_drug = torch.zeros_like(in_range, dtype=torch.bool)
            not_morgan_drug[in_range] = ~self.drug_mask[flat[in_range]]

            use_gene2vec = in_feat_range & not_morgan_drug

            if self.gene2vec_mask is not None and use_gene2vec.any():
                safe_idx = flat.detach().cpu().clamp(min=0, max=feat_n - 1)
                has_feat = self.gene2vec_mask[safe_idx].to(
                    device=self.base_emb.weight.device
                ).bool()
                use_gene2vec = use_gene2vec & has_feat

            if use_gene2vec.any():
                local_gene_cpu = flat[use_gene2vec].detach().cpu()
                gf = self.gene2vec_matrix[local_gene_cpu].to(
                    device=self.base_emb.weight.device,
                    dtype=self.base_emb.weight.dtype,
                )
                gf_emb = self.v6_gene2vec_encoder(gf)

                if self.gene2vec_mode == "replace":
                    out[use_gene2vec] = gf_emb
                else:
                    out[use_gene2vec] = out[use_gene2vec] + gf_emb

        if not hasattr(self, "_v6f_raw_debug_printed"):
            self._v6f_raw_debug_printed = False

        if not self._v6f_raw_debug_printed:
            print(
                "[V6F_EMB_RAW_FORWARD] ACTIVE: "
                f"requested={int(flat.numel())}, "
                f"morgan_rows={int(use_morgan.sum().detach().cpu())}, "
                f"gene2vec_rows={int(use_gene2vec.sum().detach().cpu())}, "
                f"mode={self.gene2vec_mode}"
            )
            self._v6f_raw_debug_printed = True

        return out.reshape(*original_shape, self.embedding_dim)

    def _raw_weight(self):
        idx = torch.arange(
            self.num_embeddings,
            device=self.base_emb.weight.device,
            dtype=torch.long,
        )
        return self._raw_forward(idx)

    def forward(self, idx):
        """
        Final perturbation embedding.

        Raw feature stage:
            base / Morgan / Gene2Vec

        Graph stage:
            relation-aware gated graph propagation over unified graph nodes

        Returned rows:
            graph-enhanced rows for unified graph nodes;
            raw fallback rows for extra old GEARS perturbations outside unified graph.
        """
        idx = torch.as_tensor(idx, device=self.base_emb.weight.device, dtype=torch.long)
        original_shape = idx.shape
        flat = idx.reshape(-1)

        raw_out = self._raw_forward(idx)

        if self.v5_rel_gnn is None or self.rel_graph_dict is None or len(self.rel_graph_dict) == 0:
            return raw_out

        all_raw = self._raw_weight()
        all_graph = self.v5_rel_gnn(all_raw, self.rel_graph_dict)

        max_node = -1
        for rel_obj in self.rel_graph_dict.values():
            e = rel_obj["edge_index"]
            if e.numel() > 0:
                max_node = max(max_node, int(e.max()))
        graph_n = max_node + 1

        out_flat = raw_out.reshape(-1, self.embedding_dim).clone()

        # Only unified graph rows have graph topology.
        valid_graph_rows = (
            (flat >= 0)
            & (flat < self.num_embeddings)
            & (flat < graph_n)
        )

        if valid_graph_rows.any():
            out_flat[valid_graph_rows] = all_graph[flat[valid_graph_rows]]

        if not hasattr(self, "_v6f_graph_debug_printed"):
            self._v6f_graph_debug_printed = False

        if not self._v6f_graph_debug_printed:
            with torch.no_grad():
                n = min(graph_n, all_raw.shape[0])
                diff = all_graph[:n] - all_raw[:n]
                raw_norm = float(all_raw[:n].norm().detach().cpu())
                diff_norm = float(diff.norm().detach().cpu())
                relative_diff = diff_norm / (raw_norm + 1e-12)

            print(
                "[V6F_GRAPH_FORWARD] ACTIVE: "
                f"graph_n={graph_n}, "
                f"requested={int(flat.numel())}, "
                f"valid_graph_rows={int(valid_graph_rows.sum().detach().cpu())}, "
                f"raw_norm={raw_norm:.6f}, "
                f"diff_norm={diff_norm:.6f}, "
                f"relative_diff={relative_diff:.6f}"
            )
            try:
                print("[V6F_GRAPH_FORWARD] gate_info:", self.v5_rel_gnn.get_gate_info())
            except Exception as e:
                print("[V6F_GRAPH_FORWARD] gate_info_failed:", e)

            self._v6f_graph_debug_printed = True

        return out_flat.reshape(*original_shape, self.embedding_dim)



def _build_aligned_condition_to_idx(nodes, sample, old_vocab_df):
    """Build a strict condition -> aligned index map.

    Any alias that points to more than one semantic unified node is unsafe.
    Such aliases are removed completely instead of keeping the first mapping.
    The removed aliases are returned for audit output. If a real DataLoader
    condition depends only on one of these removed aliases, the full alignment
    audit will fail before training.
    """
    gene_name_to_node = {}
    drug_name_to_node = {}
    for _, r in nodes.iterrows():
        node_id = int(r["node_id"])
        node_name = str(r["node_name"])
        node_type = str(r["node_type"]).lower()
        if node_type == "gene":
            gene_name_to_node[_norm_key(node_name)] = node_id
            gene_name_to_node[_norm_key(node_name + "+ctrl")] = node_id
        elif node_type == "drug":
            drug_name_to_node[_norm_key(node_name)] = node_id
            drug_name_to_node[_norm_key(node_name + "+ctrl")] = node_id
            for kk in v4c_candidate_keys_from_pert_name(node_name):
                drug_name_to_node[_norm_key(kk)] = node_id
                drug_name_to_node[_norm_key(kk + "+ctrl")] = node_id

    condition_to_idx = {}
    condition_type = {}
    condition_sources = {}
    ambiguous_targets = {}

    def _target_record(node_id, typ, source):
        node_id = int(node_id)
        node_name = ""
        node_type = str(typ)
        if 0 <= node_id < len(nodes):
            node_name = str(nodes.iloc[node_id]["node_name"])
            node_type = str(nodes.iloc[node_id]["node_type"]).lower()
        return (node_id, node_name, node_type, str(source))

    def add_cond(alias, node_id, typ, source):
        k = _norm_key(alias)
        if not k or k in {"ctrl", "control", "dmso", "nan", "none", "-1"}:
            return

        new_target = _target_record(node_id, typ, source)

        # Once an alias is known to be ambiguous, never put it back into the
        # usable map. Continue collecting all targets for the audit file.
        if k in ambiguous_targets:
            ambiguous_targets[k].add(new_target)
            return

        old = condition_to_idx.get(k)
        old_typ = condition_type.get(k)
        if old is not None and (int(old) != int(node_id) or str(old_typ) != str(typ)):
            old_sources = condition_sources.get(k, {"existing_mapping"})
            targets = set()
            for old_source in old_sources:
                targets.add(_target_record(old, old_typ, old_source))
            targets.add(new_target)
            ambiguous_targets[k] = targets

            # Critical fix: remove the unsafe alias entirely. Do not keep the
            # first mapping and do not mark a usable row as AMBIGUOUS.
            condition_to_idx.pop(k, None)
            condition_type.pop(k, None)
            condition_sources.pop(k, None)
            return

        condition_to_idx[k] = int(node_id)
        condition_type[k] = str(typ)
        condition_sources.setdefault(k, set()).add(str(source))

    # Gene conditions from unified_nodes and old GEARS vocab.
    for k, node_id in gene_name_to_node.items():
        add_cond(k, node_id, "gene", "unified_gene_name")
    for _, r in old_vocab_df.iterrows():
        name = str(r["pert_name"])
        base = _strip_ctrl_suffix(name)
        node_id = gene_name_to_node.get(_norm_key(base))
        if node_id is not None:
            add_cond(name, node_id, "gene", "old_gears_gene_vocab")
            add_cond(base, node_id, "gene", "old_gears_gene_vocab")
            add_cond(base + "+ctrl", node_id, "gene", "old_gears_gene_vocab")

    # Drug conditions from sample table are most reliable.
    for _, row in sample.iterrows():
        if "drug_node_id" not in row.index or pd.isna(row.get("drug_node_id")):
            continue
        try:
            node_id = int(row.get("drug_node_id"))
        except Exception:
            continue
        if not (0 <= node_id < len(nodes)):
            continue
        if str(nodes.iloc[node_id]["node_type"]).lower() != "drug":
            continue
        for a in _condition_aliases_from_row(row):
            add_cond(a, node_id, "drug", "sample_table_alias")
            base = _strip_ctrl_suffix(a)
            add_cond(base, node_id, "drug", "sample_table_alias")
            add_cond(base + "+ctrl", node_id, "drug", "sample_table_alias")
            for kk in v4c_candidate_keys_from_pert_name(a):
                add_cond(kk, node_id, "drug", "sample_table_candidate_key")
                add_cond(kk + "+ctrl", node_id, "drug", "sample_table_candidate_key")

    for k, node_id in drug_name_to_node.items():
        add_cond(k, node_id, "drug", "unified_drug_name")

    ambiguous_condition_aliases_removed = []
    for condition_key, targets in sorted(ambiguous_targets.items(), key=lambda x: x[0]):
        targets_sorted = sorted(targets, key=lambda x: (x[0], x[1], x[2], x[3]))
        ambiguous_condition_aliases_removed.append({
            "condition_key": condition_key,
            "target_count": int(len({x[0] for x in targets_sorted})),
            "target_aligned_indices": "|".join(str(x[0]) for x in targets_sorted),
            "target_node_names": "|".join(str(x[1]) for x in targets_sorted),
            "target_node_types": "|".join(str(x[2]) for x in targets_sorted),
            "sources": "|".join(str(x[3]) for x in targets_sorted),
        })

    return condition_to_idx, condition_type, ambiguous_condition_aliases_removed

def _lookup_aligned_pert_idx(cond, condition_to_idx):
    raw = _norm_name(cond)
    keys = [raw, _strip_ctrl_suffix(raw), _strip_ctrl_suffix(raw) + "+ctrl"]
    keys.extend(list(v4c_candidate_keys_from_pert_name(raw)))
    for k in keys:
        kk = _norm_key(k)
        if kk in condition_to_idx:
            return int(condition_to_idx[kk])
    return None


def _replace_batch_pert_idx_with_aligned(old_pert_idx, conds, condition_to_idx):
    new_list = []
    matched = 0
    missing = []
    for cond in conds:
        c = _norm_name(cond)
        if c.lower() in {"ctrl", "control"}:
            new_list.append([-1])
            matched += 1
            continue
        idx = _lookup_aligned_pert_idx(c, condition_to_idx)
        if idx is None:
            new_list.append([-1])
            missing.append(c)
        else:
            new_list.append([int(idx)])
            matched += 1
    return new_list, matched, missing


def build_and_install_aligned_perturbation_space(
    model,
    v4c_dir,
    unified_nodes_csv,
    out_dir,
    morgan_hidden=256,
    dropout=0.1,
    embedding_name="pert_emb",
):
    if embedding_name == "auto":
        embedding_name = "pert_emb"
    if not hasattr(model, embedding_name):
        raise RuntimeError(f"model has no embedding named {embedding_name}")
    old_emb = getattr(model, embedding_name)
    if not isinstance(old_emb, nn.Embedding):
        raise RuntimeError(f"Expected model.{embedding_name} to be nn.Embedding before aligned install, got {type(old_emb)}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    nodes = pd.read_csv(unified_nodes_csv)
    if not {"node_id", "node_name", "node_type"}.issubset(nodes.columns):
        raise RuntimeError("unified_nodes.csv must contain node_id,node_name,node_type")
    nodes = nodes.sort_values("node_id").reset_index(drop=True)
    if not np.array_equal(nodes["node_id"].astype(int).values, np.arange(len(nodes))):
        raise RuntimeError("unified_nodes.csv node_id must be 0..N-1 and equal row order")
    n_unified = int(len(nodes))

    vocab_path, old_vocab = _read_gears_pert_vocab_csv(v4c_dir=v4c_dir, out_dir=out_dir)
    old_vocab = old_vocab.sort_values("pert_emb_row").reset_index(drop=True)
    old_name_to_row = {_norm_key(r["pert_name"]): int(r["pert_emb_row"]) for _, r in old_vocab.iterrows()}

    sample_path = _sample_table_file(v4c_dir)
    sample = pd.read_csv(sample_path)
    morgan_path = _morgan_files(v4c_dir)
    morgan = np.load(morgan_path)
    if morgan.ndim != 2:
        raise RuntimeError(f"Morgan matrix must be 2D: {morgan_path}, shape={morgan.shape}")
    if morgan.shape[0] < n_unified:
        raise RuntimeError(f"Morgan matrix rows {morgan.shape[0]} < unified nodes {n_unified}; expected node_id-aligned Morgan")

    # Aligned vocabulary contract:
    #   rows [0, n_unified) == unified_nodes.csv exactly;
    #   rows [n_unified, aligned_n) == original GEARS perturbations whose semantic
    #   names do NOT occur anywhere in unified_nodes.csv.
    #
    # IMPORTANT: extra perturbations must be selected by semantic name, not by the
    # old numerical row cutoff. The old GEARS pert_emb row order is unrelated to
    # unified_nodes.csv, so `old_row >= n_unified` is not a valid semantic test.
    aligned_rows = []
    unified_name_keys = set(nodes["node_name"].astype(str).map(_norm_key).tolist())
    extra_old_rows = []
    for _, r in old_vocab.iterrows():
        old_row = int(r["pert_emb_row"])
        old_name = str(r["pert_name"])
        if _norm_key(old_name) not in unified_name_keys:
            extra_old_rows.append((old_row, old_name))

    aligned_n = n_unified + len(extra_old_rows)
    hidden_dim = int(old_emb.embedding_dim)
    aligned_base = nn.Embedding(aligned_n, hidden_dim, max_norm=True).to(old_emb.weight.device)
    with torch.no_grad():
        aligned_base.weight.normal_(mean=0.0, std=float(old_emb.weight.detach().std().cpu()) if old_emb.weight.numel() else 0.02)

        copied_gene = 0
        missing_gene = 0
        drug_nodes = 0
        for _, r in nodes.iterrows():
            node_id = int(r["node_id"])
            node_name = str(r["node_name"])
            node_type = str(r["node_type"]).lower()
            source = "random_init"
            source_old_row = -1
            if node_type == "gene":
                old_row = old_name_to_row.get(_norm_key(node_name))
                if old_row is not None and 0 <= old_row < old_emb.num_embeddings:
                    aligned_base.weight[node_id].copy_(old_emb.weight[old_row])
                    copied_gene += 1
                    source = "copied_from_old_gears_by_gene_name"
                    source_old_row = int(old_row)
                else:
                    missing_gene += 1
            elif node_type == "drug":
                drug_nodes += 1
            aligned_rows.append({
                "aligned_idx": node_id,
                "node_id": node_id,
                "node_name": node_name,
                "node_type": node_type,
                "source": source,
                "old_pert_emb_row": source_old_row,
            })

        for offset, (old_row, old_name) in enumerate(extra_old_rows):
            new_idx = n_unified + offset
            if 0 <= old_row < old_emb.num_embeddings:
                aligned_base.weight[new_idx].copy_(old_emb.weight[old_row])
            aligned_rows.append({
                "aligned_idx": int(new_idx),
                "node_id": -1,
                "node_name": old_name,
                "node_type": "extra_old_gears_pert",
                "source": "copied_extra_old_gears_by_old_row",
                "old_pert_emb_row": int(old_row),
            })

    drug_node_ids = nodes.loc[nodes["node_type"].astype(str).str.lower().eq("drug"), "node_id"].astype(int).tolist()
    valid_morgan_drug = []
    no_morgan_drug = []
    for node_id in drug_node_ids:
        fp = np.asarray(morgan[int(node_id)], dtype=np.float32)
        if np.isfinite(fp).all() and float(np.abs(fp).sum()) > 0:
            valid_morgan_drug.append(int(node_id))
        else:
            no_morgan_drug.append(int(node_id))

    wrapper = AlignedMorganPertEmbedding(
        aligned_base_emb=aligned_base,
        morgan_matrix=morgan,
        morgan_valid_node_ids=valid_morgan_drug,
        hidden=int(morgan_hidden),
        dropout=float(dropout),
    ).to(old_emb.weight.device)
    setattr(model, embedding_name, wrapper)
    model.num_perts = int(aligned_n)
    # Keep the model's internal args consistent with the replaced embedding size.
    if hasattr(model, "args") and isinstance(model.args, dict):
        model.args["num_perts"] = int(aligned_n)

    condition_to_idx, condition_type, ambiguous_condition_aliases_removed = _build_aligned_condition_to_idx(nodes, sample, old_vocab)
    model.v4c_aligned_condition_to_idx = condition_to_idx
    model.v4c_aligned_condition_type = condition_type
    # Keep this old attribute name so the existing V2 drug decoder route can reuse _lookup_fixed13_drug_node_id.
    model.v4c_fixed13_condition_to_drug_node = {k: v for k, v in condition_to_idx.items() if condition_type.get(k) == "drug"}
    model.v4c_aligned_n_unified = int(n_unified)
    model.v4c_aligned_total = int(aligned_n)
    model.v4c_aligned_old_num_perts = int(old_emb.num_embeddings)
    model.v4c_aligned_debug_printed = False

    original_forward = model.forward
    model.v4c_aligned_original_forward = original_forward

    def _forward_aligned(self, batch):
        conds = get_conditions_from_batch(batch)
        if len(conds) == 0 or not hasattr(batch, "pert_idx"):
            return self.v4c_aligned_original_forward(batch)
        old_pert_idx = getattr(batch, "pert_idx")
        new_pert_idx, matched, missing = _replace_batch_pert_idx_with_aligned(old_pert_idx, conds, self.v4c_aligned_condition_to_idx)
        if missing:
            raise RuntimeError(
                "[ALIGNED_ROUTE][FAIL] Some batch conditions cannot be mapped to aligned perturbation idx. "
                f"Examples: {missing[:20]}"
            )
        setattr(batch, "pert_idx", new_pert_idx)
        try:
            out = self.v4c_aligned_original_forward(batch)
        finally:
            setattr(batch, "pert_idx", old_pert_idx)
        if not self.v4c_aligned_debug_printed:
            print(f"[ALIGNED_ROUTE] routed all conditions in first batch: {matched}/{len(conds)}")
            print(f"[ALIGNED_ROUTE] condition examples: {conds[:8]}")
            print(f"[ALIGNED_ROUTE] model.num_perts={self.num_perts}, unified_prefix={self.v4c_aligned_n_unified}")
            self.v4c_aligned_debug_printed = True
        return out

    import types
    model.forward = types.MethodType(_forward_aligned, model)

    aligned_vocab = pd.DataFrame(aligned_rows)
    aligned_vocab.to_csv(out_dir / "aligned_pert_vocab.csv", index=False)
    pd.DataFrame([
        {"condition_key": k, "aligned_idx": v, "condition_type": condition_type.get(k, "")}
        for k, v in sorted(condition_to_idx.items(), key=lambda x: x[0])
    ]).to_csv(out_dir / "condition_to_aligned_idx.csv", index=False)

    ambiguous_removed_csv = out_dir / "ambiguous_condition_aliases_removed.csv"
    pd.DataFrame(
        ambiguous_condition_aliases_removed,
        columns=[
            "condition_key", "target_count", "target_aligned_indices",
            "target_node_names", "target_node_types", "sources",
        ],
    ).to_csv(ambiguous_removed_csv, index=False)
    model.v4c_aligned_ambiguous_condition_aliases_removed = ambiguous_condition_aliases_removed

    report = {
        "status": "BUILT_NOT_YET_DATALOADER_AUDITED",
        "unified_node_count": int(n_unified),
        "old_gears_pert_emb_rows": int(old_emb.num_embeddings),
        "aligned_pert_emb_rows": int(aligned_n),
        "extra_old_gears_perturbations_appended": int(len(extra_old_rows)),
        "extra_selection_rule": "old GEARS pert_name not present in unified_nodes.node_name",
        "unified_prefix_semantic_mismatch": 0,
        "gene_nodes": int((nodes["node_type"].astype(str).str.lower() == "gene").sum()),
        "drug_nodes": int(len(drug_node_ids)),
        "gene_nodes_copied_from_old_gears_by_name": int(copied_gene),
        "gene_nodes_random_init_missing_in_old_gears": int(missing_gene),
        "drug_nodes_with_valid_morgan": int(len(valid_morgan_drug)),
        "drug_nodes_without_valid_morgan_trainable_embedding": int(len(no_morgan_drug)),
        "condition_alias_count": int(len(condition_to_idx)),
        "ambiguous_condition_aliases_removed": int(len(ambiguous_condition_aliases_removed)),
        "ambiguous_condition_aliases_removed_csv": str(ambiguous_removed_csv),
        "gears_pert_vocab_csv": str(vocab_path),
        "unified_nodes_csv": str(unified_nodes_csv),
        "sample_table_csv": str(sample_path),
        "morgan_path": str(morgan_path),
    }
    _dump_json_safe(report, out_dir / "alignment_report_pre_audit.json")
    print("\n[ALIGNED] Installed aligned perturbation space")
    print(json.dumps(_json_safe_obj(report), ensure_ascii=False, indent=2))
    return model, report


def audit_aligned_dataloader(model, loaders, out_dir, max_batches=None):
    """Hard-check that every observed batch condition is routed to aligned idx.

    This audit validates both semantic condition -> aligned_idx lookup and the
    actual `_replace_batch_pert_idx_with_aligned` output used by the forward hook.
    The original DataLoader pert_idx may remain in the old GEARS index space;
    success means the routed pert_idx is correct before GEARS consumes it.
    """
    out_dir = Path(out_dir)
    rows = []
    fail = []
    cond_to_idx = getattr(model, "v4c_aligned_condition_to_idx", None)
    cond_type = getattr(model, "v4c_aligned_condition_type", {})
    n_unified = int(getattr(model, "v4c_aligned_n_unified", -1))
    n_total = int(getattr(model, "v4c_aligned_total", -1))
    if cond_to_idx is None:
        raise RuntimeError("model has no v4c_aligned_condition_to_idx; aligned install did not run")

    def first_int(x):
        try:
            if torch.is_tensor(x):
                vals = x.detach().cpu().reshape(-1).tolist()
            elif isinstance(x, np.ndarray):
                vals = x.reshape(-1).tolist()
            elif isinstance(x, (list, tuple)):
                vals = list(x)
            else:
                vals = [x]
            for v in vals:
                try:
                    return int(v)
                except Exception:
                    continue
        except Exception:
            pass
        return -999999

    for split_name, loader in loaders.items():
        for bidx, batch in enumerate(loader):
            if max_batches is not None and bidx >= int(max_batches):
                break
            conds = get_conditions_from_batch(batch)
            original = getattr(batch, "pert_idx", None)
            if original is None:
                routed, missing = None, list(conds)
            else:
                routed, _, missing = _replace_batch_pert_idx_with_aligned(
                    original, conds, cond_to_idx
                )

            for i, cond in enumerate(conds):
                c = _norm_name(cond)
                if c.lower() in {"ctrl", "control"}:
                    idx = -1
                    typ = "ctrl"
                    semantic_ok = True
                else:
                    idx0 = _lookup_aligned_pert_idx(c, cond_to_idx)
                    idx = -999 if idx0 is None else int(idx0)
                    typ = cond_type.get(_norm_key(c), cond_type.get(_norm_key(_strip_ctrl_suffix(c)), ""))
                    semantic_ok = idx0 is not None and 0 <= idx < n_total
                    if typ in {"gene", "drug"}:
                        semantic_ok = semantic_ok and idx < n_unified
                    semantic_ok = semantic_ok and typ != "AMBIGUOUS"

                try:
                    original_idx = first_int(original[i]) if original is not None else -999999
                except Exception:
                    original_idx = -999999
                try:
                    routed_idx = first_int(routed[i]) if routed is not None else -999999
                except Exception:
                    routed_idx = -999999
                route_ok = routed_idx == idx
                ok = bool(semantic_ok and route_ok and c not in missing)

                rec = {
                    "split": split_name,
                    "batch": int(bidx),
                    "sample_i_in_batch": int(i),
                    "condition": c,
                    "original_batch_pert_idx": int(original_idx),
                    "expected_aligned_idx": int(idx),
                    "routed_batch_pert_idx": int(routed_idx),
                    "condition_type": typ,
                    "semantic_ok": bool(semantic_ok),
                    "route_ok": bool(route_ok),
                    "ok": bool(ok),
                }
                rows.append(rec)
                if not ok:
                    fail.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "alignment_batch_condition_audit.csv", index=False)
    summary = {
        "status": "PASS" if len(fail) == 0 else "FAIL",
        "checked_rows": int(len(rows)),
        "failed_rows": int(len(fail)),
        "route_failed_rows": int((~df["route_ok"].astype(bool)).sum()) if not df.empty else 0,
        "semantic_failed_rows": int((~df["semantic_ok"].astype(bool)).sum()) if not df.empty else 0,
        "unique_conditions": int(df["condition"].nunique()) if not df.empty else 0,
        "by_type": df["condition_type"].value_counts(dropna=False).to_dict() if not df.empty else {},
        "n_unified": int(n_unified),
        "n_total": int(n_total),
        "max_batches": None if max_batches is None else int(max_batches),
        "audit_csv": str(out_dir / "alignment_batch_condition_audit.csv"),
    }
    _dump_json_safe(summary, out_dir / "alignment_report.json")
    print("\n[ALIGNED_AUDIT]")
    print(json.dumps(_json_safe_obj(summary), ensure_ascii=False, indent=2))
    if fail:
        raise RuntimeError(f"[ALIGNED_AUDIT][FAIL] {len(fail)} condition rows failed. See {out_dir / 'alignment_batch_condition_audit.csv'}")
    return summary


class V4CExistingUnifiedMorganPertEmbedding(nn.Module):
    """
    fixed13:
    复用 unified_nodes.csv 里已经存在的 drug node_id，不再 append 新 drug node。

    对于 drug node rows:
        embedding = MorganEncoder(v4c_all_node_morgan_raw[node_id])
    对于 gene rows / 没有 Morgan 的 rows:
        embedding = 原始 GEARS pert_emb(row)
    """
    def __init__(self, base_emb, morgan_matrix, drug_node_ids, hidden=256, dropout=0.1):
        super().__init__()
        self.base_emb = base_emb
        self.num_embeddings = int(base_emb.num_embeddings)
        self.embedding_dim = int(base_emb.embedding_dim)

        morgan_matrix = np.asarray(morgan_matrix, dtype=np.float32)
        self.register_buffer("morgan_matrix", torch.as_tensor(morgan_matrix, dtype=torch.float32))

        fp_dim = int(morgan_matrix.shape[1])
        self.morgan_encoder = nn.Sequential(
            nn.Linear(fp_dim, int(hidden)),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden), self.embedding_dim),
        )

        valid = []
        for x in drug_node_ids:
            try:
                i = int(x)
            except Exception:
                continue
            if 0 <= i < self.num_embeddings and 0 <= i < morgan_matrix.shape[0]:
                fp = morgan_matrix[i]
                if np.isfinite(fp).all() and float(np.abs(fp).sum()) > 0:
                    valid.append(i)

        drug_mask = torch.zeros(self.num_embeddings, dtype=torch.bool)
        if valid:
            drug_mask[torch.as_tensor(valid, dtype=torch.long)] = True
        self.register_buffer("drug_mask", drug_mask)
        self.valid_drug_node_ids = [int(x) for x in valid]

        # V5 relation-aware gated graph encoder.
        # It is activated only when V5_REL_GRAPH_DICT is filled and V5_REL_GRAPH_LAYERS > 0.
        self.rel_graph_dict = globals().get("V5_REL_GRAPH_DICT", None)
        self.v5_rel_gnn = None
        self.v5_graph_layers = int(globals().get("V5_REL_GRAPH_LAYERS", 0) or 0)

        if self.rel_graph_dict is not None and self.v5_graph_layers > 0:
            rel_names = list(self.rel_graph_dict.keys())
            self.v5_rel_gnn = V5RelationGatedGraphEncoder(
                hidden_dim=self.embedding_dim,
                relation_names=rel_names,
                num_layers=self.v5_graph_layers,
                init_gate=float(globals().get("V5_GATE_INIT", -3.0)),
                dropout=float(globals().get("V5_GRAPH_DROPOUT", 0.0)),
            )
            print(f"[V5] Installed relation-aware gated pert_emb: relations={rel_names}, layers={self.v5_graph_layers}")
            print(f"[V5] Initial relation gates: {self.v5_rel_gnn.get_gate_info()}")
        else:
            print("[V5] relation-aware gated pert_emb disabled; using raw aligned/Morgan pert_emb.")

    @property
    def weight(self):
        idx = torch.arange(self.num_embeddings, device=self.base_emb.weight.device)
        return self.forward(idx)

    def _raw_forward(self, idx):
        """
        Raw aligned/Morgan perturbation embedding without graph propagation.
        """
        idx = torch.as_tensor(idx, device=self.base_emb.weight.device, dtype=torch.long)
        original_shape = idx.shape
        flat = idx.reshape(-1)

        out = self.base_emb(flat)
        in_range = (flat >= 0) & (flat < self.num_embeddings)
        drug = torch.zeros_like(in_range, dtype=torch.bool)
        if in_range.any():
            drug[in_range] = self.drug_mask[flat[in_range]]

        if drug.any():
            local = flat[drug]
            fp = self.morgan_matrix[local].to(device=self.base_emb.weight.device, dtype=self.base_emb.weight.dtype)
            out[drug] = self.morgan_encoder(fp)

        # V6F: Gene nodes with Gene2Vec use Gene2Vec encoder;
        # missing Gene2Vec genes fall back to trainable base embedding.
        if self.v6_gene2vec_encoder is not None and in_range.any():
            gene = torch.zeros_like(in_range, dtype=torch.bool)
            gene[in_range] = (~self.drug_mask[flat[in_range]])

            # Gene2Vec matrix is aligned to unified nodes only.
            feat_n = int(self.gene2vec_matrix.shape[0])
            feat_range = flat < feat_n
            gene = gene & feat_range

            if self.gene2vec_mask is not None:
                safe_idx = flat.detach().cpu().clamp(min=0, max=feat_n - 1)
                has_feat = self.gene2vec_mask[safe_idx].to(device=self.base_emb.weight.device).bool()
                gene = gene & has_feat

            if gene.any():
                local_gene_cpu = flat[gene].detach().cpu()
                gf = self.gene2vec_matrix[local_gene_cpu].to(
                    device=self.base_emb.weight.device,
                    dtype=self.base_emb.weight.dtype,
                )
                gf_emb = self.v6_gene2vec_encoder(gf)

                if self.gene2vec_mode == "replace":
                    out[gene] = gf_emb
                else:
                    out[gene] = out[gene] + gf_emb

        return out.reshape(*original_shape, self.embedding_dim)

    def _raw_weight(self):
        idx = torch.arange(self.num_embeddings, device=self.base_emb.weight.device, dtype=torch.long)
        return self._raw_forward(idx)

    def forward(self, idx):
        idx = torch.as_tensor(idx, device=self.base_emb.weight.device, dtype=torch.long)
        original_shape = idx.shape
        flat = idx.reshape(-1)

        if self.v5_rel_gnn is None:
            return self._raw_forward(idx)

        # Build all perturbation embeddings, propagate with relation-aware gated GNN,
        # then gather requested rows.
        all_raw = self._raw_weight()
        all_gated = self.v5_rel_gnn(all_raw, self.rel_graph_dict)

        out = all_gated[flat]
        return out.reshape(*original_shape, self.embedding_dim)


def _build_fixed13_condition_to_unified_node(v4c_dir, unified_nodes_csv):
    v4c_dir = Path(v4c_dir)
    sample_path = _sample_table_file(v4c_dir)
    morgan_path = _morgan_files(v4c_dir)
    sample = pd.read_csv(sample_path)
    nodes = pd.read_csv(unified_nodes_csv)
    morgan = np.load(morgan_path)

    if "node_type" not in nodes.columns or "node_name" not in nodes.columns:
        raise RuntimeError("unified_nodes.csv 必须包含 node_type 和 node_name 列")

    drug_nodes = nodes[nodes["node_type"].astype(str).str.lower().eq("drug")].copy()
    drug_node_ids = drug_nodes["node_id"].astype(int).tolist() if "node_id" in drug_nodes.columns else drug_nodes.index.astype(int).tolist()

    cond_to_node = {}
    rows = []
    valid_rows = 0

    def add_alias(alias, node_id, source):
        k = _norm_key(alias)
        if not k or k in {"ctrl", "control", "dmso", "nan", "none"}:
            return
        cond_to_node.setdefault(k, int(node_id))
        base = _strip_ctrl_suffix(alias)
        kb = _norm_key(base)
        if kb:
            cond_to_node.setdefault(kb, int(node_id))
            cond_to_node.setdefault(_norm_key(base + "+ctrl"), int(node_id))
        for kk in v4c_candidate_keys_from_pert_name(alias):
            if kk:
                cond_to_node.setdefault(_norm_key(kk), int(node_id))

    # 1) sample table 是最可靠来源：condition / drug_pert_iname_raw -> drug_node_id
    for i, row in sample.iterrows():
        if "drug_node_id" not in row.index or pd.isna(row.get("drug_node_id")):
            rows.append({"sample_i": int(i), "status": "no_drug_node_id", "node_id": -1})
            continue
        try:
            node_id = int(row.get("drug_node_id"))
        except Exception:
            rows.append({"sample_i": int(i), "status": "bad_drug_node_id", "node_id": -1})
            continue
        if not (0 <= node_id < len(nodes)):
            rows.append({"sample_i": int(i), "status": "drug_node_id_out_of_range", "node_id": node_id})
            continue
        if str(nodes.iloc[node_id]["node_type"]).lower() != "drug":
            rows.append({"sample_i": int(i), "status": "node_id_not_drug", "node_id": node_id, "node_type": str(nodes.iloc[node_id]["node_type"])})
            continue

        fp_ok = False
        if 0 <= node_id < morgan.shape[0]:
            fp = np.asarray(morgan[node_id], dtype=np.float32)
            fp_ok = bool(np.isfinite(fp).all() and float(np.abs(fp).sum()) > 0)

        aliases = _condition_aliases_from_row(row)
        for a in aliases:
            add_alias(a, node_id, "sample")

        rows.append({
            "sample_i": int(i),
            "status": "ok" if fp_ok else "ok_but_zero_or_missing_morgan",
            "node_id": int(node_id),
            "node_name": str(nodes.iloc[node_id]["node_name"]),
            "fp_ok": bool(fp_ok),
            "condition": _norm_name(row.get("condition", "")),
            "drug_pert_iname_raw": _norm_name(row.get("drug_pert_iname_raw", "")),
            "aliases": "|".join(aliases[:30]),
        })
        valid_rows += 1

    # 2) unified_nodes drug name 作为 fallback
    for _, r in drug_nodes.iterrows():
        node_id = int(r["node_id"]) if "node_id" in drug_nodes.columns else int(r.name)
        name = str(r["node_name"])
        add_alias(name, node_id, "unified_nodes")
        add_alias(name + "+ctrl", node_id, "unified_nodes")

    debug_csv = v4c_dir / "debug_fixed13_condition_to_unified_drug_node.csv"
    pd.DataFrame(rows).to_csv(debug_csv, index=False)

    print(f"[V4C_FIXED13] unified_nodes: {unified_nodes_csv}")
    print(f"[V4C_FIXED13] unified node count: {len(nodes)}")
    print(f"[V4C_FIXED13] existing drug nodes in unified graph: {len(drug_node_ids)}")
    print(f"[V4C_FIXED13] sample table: {sample_path}")
    print(f"[V4C_FIXED13] sample rows with valid drug_node_id: {valid_rows} / {len(sample)}")
    print(f"[V4C_FIXED13] condition -> unified drug node aliases: {len(cond_to_node)}")
    print(f"[V4C_FIXED13] Morgan matrix: {morgan_path}, shape={tuple(morgan.shape)}")
    print(f"[V4C_FIXED13] debug csv: {debug_csv}")

    if len(cond_to_node) == 0:
        raise RuntimeError("fixed13 failed: condition_to_unified_drug_node 为空")

    return cond_to_node, drug_node_ids, morgan, int(morgan.shape[1]), debug_csv, valid_rows, len(drug_nodes)


def _lookup_fixed13_drug_node_id(cond, cond_to_node):
    for k in _condition_aliases_from_row(pd.Series({"condition": cond})):
        kk = _norm_key(k)
        if kk in cond_to_node:
            return int(cond_to_node[kk])
    raw = _norm_name(cond)
    base = _strip_ctrl_suffix(raw)
    keys = [raw, base, base + "+ctrl"] + list(v4c_candidate_keys_from_pert_name(raw))
    for k in keys:
        kk = _norm_key(k)
        if kk in cond_to_node:
            return int(cond_to_node[kk])
    return None


def _replace_pert_idx_with_existing_unified_drug_nodes(old_pert_idx, conds, cond_to_node):
    n = len(conds)
    drug_node_ids = [_lookup_fixed13_drug_node_id(c, cond_to_node) for c in conds]
    if all(x is None for x in drug_node_ids):
        return old_pert_idx, 0

    if isinstance(old_pert_idx, (list, tuple)) and len(old_pert_idx) == n:
        new_list = list(old_pert_idx)
        matched = 0
        for i, node_id in enumerate(drug_node_ids):
            if node_id is None:
                continue
            old_item = new_list[i]
            if torch.is_tensor(old_item):
                new_list[i] = torch.as_tensor([int(node_id)], dtype=old_item.dtype, device=old_item.device)
            elif isinstance(old_item, np.ndarray):
                new_list[i] = np.asarray([int(node_id)], dtype=old_item.dtype)
            else:
                new_list[i] = [int(node_id)]
            matched += 1
        return new_list, matched

    if torch.is_tensor(old_pert_idx):
        new_t = old_pert_idx.clone()
        matched = 0
        if new_t.dim() == 1 and new_t.shape[0] == n:
            for i, node_id in enumerate(drug_node_ids):
                if node_id is not None:
                    new_t[i] = int(node_id)
                    matched += 1
            return new_t, matched
        if new_t.dim() == 2 and new_t.shape[0] == n:
            for i, node_id in enumerate(drug_node_ids):
                if node_id is not None:
                    new_t[i].fill_(-1)
                    new_t[i, 0] = int(node_id)
                    matched += 1
            return new_t, matched

    # fallback: 按 batch size 构造 list；gene 样本保留旧值，drug 样本替换为 unified drug node_id
    new_list = []
    matched = 0
    for i, node_id in enumerate(drug_node_ids):
        if node_id is not None:
            new_list.append([int(node_id)])
            matched += 1
        else:
            try:
                new_list.append(old_pert_idx[i])
            except Exception:
                new_list.append([])
    return new_list, matched


def install_fixed13_existing_unified_drug_nodes(
    model,
    cond_to_node,
    drug_node_ids,
    morgan_matrix,
    morgan_dim,
    morgan_hidden=256,
    dropout=0.1,
    embedding_name="pert_emb",
):
    if not hasattr(model, embedding_name):
        raise RuntimeError(f"model has no embedding named {embedding_name}")
    base_emb = getattr(model, embedding_name)
    if not isinstance(base_emb, nn.Embedding):
        raise RuntimeError(f"model.{embedding_name} is not nn.Embedding, actual={type(base_emb)}")

    old_num_perts = int(base_emb.num_embeddings)
    hidden_dim = int(base_emb.embedding_dim)

    wrapper = V4CExistingUnifiedMorganPertEmbedding(
        base_emb=base_emb,
        morgan_matrix=morgan_matrix,
        drug_node_ids=drug_node_ids,
        hidden=int(morgan_hidden),
        dropout=float(dropout),
    ).to(base_emb.weight.device)

    setattr(model, embedding_name, wrapper)
    # 关键：不要把 num_perts 改成 8606。GEARS 内部还有自己的 perturbation vocab，保留原长度最安全。
    model.num_perts = old_num_perts

    model.v4c_fixed13_condition_to_drug_node = cond_to_node
    model.v4c_fixed13_original_forward = model.forward
    model.v4c_fixed13_debug_printed = False
    model.v4c_fixed13_old_num_perts = old_num_perts
    model.v4c_fixed13_drug_nodes_with_morgan = int(len(wrapper.valid_drug_node_ids))

    def _forward_fixed13(self, batch):
        # 这里必须直接读取 batch 的 condition/pert 列表。
        # 不能用 batch.y.shape[0] 推断样本数，因为 PyG batch 里 y 可能是 batch_size*num_genes。
        conds = get_conditions_from_batch(batch)
        if len(conds) == 0 or not hasattr(batch, "pert_idx"):
            return self.v4c_fixed13_original_forward(batch)

        old_pert_idx = getattr(batch, "pert_idx")
        new_pert_idx, matched = _replace_pert_idx_with_existing_unified_drug_nodes(
            old_pert_idx=old_pert_idx,
            conds=conds,
            cond_to_node=self.v4c_fixed13_condition_to_drug_node,
        )

        setattr(batch, "pert_idx", new_pert_idx)
        try:
            out = self.v4c_fixed13_original_forward(batch)
        finally:
            setattr(batch, "pert_idx", old_pert_idx)

        if not hasattr(self, "v4c_fixed13_route_calls"):
            self.v4c_fixed13_route_calls = 0
            self.v4c_fixed13_route_matched_total = 0
            self.v4c_fixed13_route_sample_total = 0

        self.v4c_fixed13_route_calls += 1
        self.v4c_fixed13_route_matched_total += int(matched)
        self.v4c_fixed13_route_sample_total += int(len(conds))

        if (not self.v4c_fixed13_debug_printed) and (matched > 0 or self.v4c_fixed13_route_calls <= 3):
            print(f"[V4C_FIXED13_ROUTE] batch={self.v4c_fixed13_route_calls}, routed={matched}/{len(conds)}")
            print(f"[V4C_FIXED13_ROUTE] condition examples: {conds[:8]}")
            print(f"[V4C_FIXED13_ROUTE] cumulative routed={self.v4c_fixed13_route_matched_total}/{self.v4c_fixed13_route_sample_total}")
            print(f"[V4C_FIXED13_ROUTE] keep model.num_perts={self.v4c_fixed13_old_num_perts}")
            print(f"[V4C_FIXED13_ROUTE] drug node rows with nonzero Morgan inside pert_emb range: {self.v4c_fixed13_drug_nodes_with_morgan}")
            if matched > 0:
                self.v4c_fixed13_debug_printed = True

        if self.v4c_fixed13_route_calls in {50, 100, 200, 500}:
            print(f"[V4C_FIXED13_ROUTE] cumulative after {self.v4c_fixed13_route_calls} forward calls: routed={self.v4c_fixed13_route_matched_total}/{self.v4c_fixed13_route_sample_total}")
        return out

    import types
    model.forward = types.MethodType(_forward_fixed13, model)

    print("\n[V4C_FIXED13] Installed Morgan on EXISTING unified drug nodes")
    print(f"[V4C_FIXED13] target embedding: {embedding_name}, base shape=({old_num_perts}, {hidden_dim})")
    print(f"[V4C_FIXED13] existing graph drug nodes: {len(drug_node_ids)}")
    print(f"[V4C_FIXED13] drug node rows with nonzero Morgan inside pert_emb range: {len(wrapper.valid_drug_node_ids)}")
    print(f"[V4C_FIXED13] Morgan encoder: {morgan_dim} -> {morgan_hidden} -> {hidden_dim}")
    print("[V4C_FIXED13] no appended drug nodes")
    print("[V4C_FIXED13] no 978-d output residual head")
    print("[V4C_FIXED13] drug samples use unified_nodes drug node_id, so graph edges can be used by GEARS perturbation GNN")

    return model, int(len(wrapper.valid_drug_node_ids)), int(old_num_perts)


def attach_v4c_morgan_drug_embedding(
    model,
    gears_obj,
    pert_data,
    config,
    v4c_dir,
    unified_nodes_csv,
    hidden_size=64,
    morgan_hidden=256,
    embedding_name="pert_emb",
    dropout=0.1,
    scale=1.0,
    out_dir=None,
):
    """Aligned replacement for the old fixed13 attachment.

    The old fixed13 code only routed drug samples to unified drug node_id and
    left gene samples in the original GEARS index space. This function replaces
    model.pert_emb with an aligned embedding and installs a forward hook that
    remaps every batch condition, gene and drug, to aligned indices.
    """
    if out_dir is None:
        out_dir = Path(v4c_dir) / "aligned_debug"
    model, report = build_and_install_aligned_perturbation_space(
        model=model,
        v4c_dir=v4c_dir,
        unified_nodes_csv=unified_nodes_csv,
        out_dir=out_dir,
        morgan_hidden=morgan_hidden,
        dropout=dropout,
        embedding_name=embedding_name,
    )
    # Keep the GEARS wrapper/config consistent so saved config.pkl records the
    # aligned perturbation vocabulary size rather than the original size.
    if hasattr(gears_obj, "num_perts"):
        gears_obj.num_perts = int(report["aligned_pert_emb_rows"])
    if hasattr(gears_obj, "config") and isinstance(gears_obj.config, dict):
        gears_obj.config["num_perts"] = int(report["aligned_pert_emb_rows"])
    if isinstance(config, dict):
        config["num_perts"] = int(report["aligned_pert_emb_rows"])
    return "aligned_unified_prefix_with_morgan_drug_override", int(report["drug_nodes_with_valid_morgan"]), int(report["aligned_pert_emb_rows"])




class V2StateXDiffDrugGeneAttentionDecoder(nn.Module):
    """
    StateXDiff-inspired drug branch decoder.

    It does NOT replace the upstream GEARS/GNN encoder. Instead, it takes:
      - GNN-propagated gene tokens from the GEARS gene/coexpression encoder
      - GNN-propagated drug token from the GEARS perturbation/unified graph encoder
      - paired-control expression as residual background

    Then it predicts drug-induced delta gene-by-gene:
        pred_expr = ctrl_expr + pred_delta
    """
    def __init__(
        self,
        hidden_size: int,
        num_genes: int,
        num_heads: int = 4,
        ffn_hidden: int = 128,
        dropout: float = 0.1,
        use_self_attn: bool = True,
    ):
        super().__init__()
        hidden_size = int(hidden_size)
        num_heads = int(num_heads)
        if hidden_size % max(num_heads, 1) != 0:
            print(f"[V2_DECODER][WARN] hidden_size={hidden_size} is not divisible by heads={num_heads}; use heads=1.")
            num_heads = 1

        self.hidden_size = hidden_size
        self.num_genes = int(num_genes)
        self.num_heads = int(num_heads)
        self.use_self_attn = bool(use_self_attn)

        self.ctrl_proj = nn.Sequential(
            nn.Linear(1, hidden_size),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_size, hidden_size),
        )
        self.gene_norm = nn.LayerNorm(hidden_size)
        self.drug_norm = nn.LayerNorm(hidden_size)

        # gene queries attend to the drug token: drug-specific gene response conditioning
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=self.num_heads,
            dropout=float(dropout),
            batch_first=True,
        )
        self.cross_norm = nn.LayerNorm(hidden_size)

        if self.use_self_attn:
            self.self_attn = nn.MultiheadAttention(
                embed_dim=hidden_size,
                num_heads=self.num_heads,
                dropout=float(dropout),
                batch_first=True,
            )
            self.self_norm = nn.LayerNorm(hidden_size)
        else:
            self.self_attn = None
            self.self_norm = None

        # Pair-wise delta head: updated gene token + drug token + multiplicative interaction.
        self.delta_head = nn.Sequential(
            nn.LayerNorm(hidden_size * 3),
            nn.Linear(hidden_size * 3, int(ffn_hidden)),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(ffn_hidden), int(ffn_hidden) // 2),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(ffn_hidden) // 2, 1),
        )

    def forward(self, gene_tokens, drug_tokens, ctrl_expr):
        """
        gene_tokens: [B, G, H], GNN-propagated gene tokens
        drug_tokens: [B, H],    GNN-propagated drug tokens
        ctrl_expr:   [B, G],    paired-control expression
        """
        if ctrl_expr.dim() != 2:
            raise RuntimeError(f"ctrl_expr must be [B, G], got {tuple(ctrl_expr.shape)}")

        gene_tokens = self.gene_norm(gene_tokens)
        drug_tokens = self.drug_norm(drug_tokens)

        ctrl_h = self.ctrl_proj(ctrl_expr.unsqueeze(-1))
        q = gene_tokens + ctrl_h

        # Cross-attention: every gene token queries one drug token.
        kv = drug_tokens.unsqueeze(1)
        cross, _ = self.cross_attn(query=q, key=kv, value=kv, need_weights=False)
        z = self.cross_norm(q + cross)

        # Optional gene-gene response smoothing after drug conditioning.
        if self.self_attn is not None:
            z2, _ = self.self_attn(query=z, key=z, value=z, need_weights=False)
            z = self.self_norm(z + z2)

        drug_expand = drug_tokens.unsqueeze(1).expand(-1, z.shape[1], -1)
        pair = torch.cat([z, drug_expand, z * drug_expand], dim=-1)

        pred_delta = self.delta_head(pair).squeeze(-1)
        pred_expr = ctrl_expr + pred_delta
        return pred_expr


def _v2_model_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device(model.args.get("device", "cpu"))


def _v2_get_num_graphs_from_batch(batch, num_genes):
    # In GEARS batches, data.batch has length B*num_genes.
    if hasattr(batch, "batch") and torch.is_tensor(batch.batch):
        try:
            return int(len(batch.batch.unique()))
        except Exception:
            pass
    try:
        x = to_sample_gene_matrix(batch.x, num_genes, "batch.x")
        return int(x.shape[0])
    except Exception:
        pass
    raise RuntimeError("Cannot infer batch size / num_graphs from batch.")


def _v2_apply_gene_pos_gnn(model, pos_emb):
    if not hasattr(model, "layers_emb_pos"):
        return pos_emb
    for idx, layer in enumerate(model.layers_emb_pos):
        pos_emb = layer(pos_emb, model.G_coexpress, model.G_coexpress_weight)
        if idx < len(model.layers_emb_pos) - 1:
            pos_emb = pos_emb.relu()
    return pos_emb


def _v2_apply_perturbation_gnn(model, pert_global_emb):
    if not hasattr(model, "sim_layers") or len(model.sim_layers) == 0:
        return pert_global_emb

    # Most GEARS versions expose G_sim / G_sim_weight after model_initialize.
    if hasattr(model, "G_sim") and getattr(model, "G_sim") is not None:
        for idx, layer in enumerate(model.sim_layers):
            pert_global_emb = layer(pert_global_emb, model.G_sim, model.G_sim_weight)
            if idx < len(model.sim_layers) - 1:
                pert_global_emb = pert_global_emb.relu()
        return pert_global_emb

    # Some local modified versions may keep relation dictionaries.
    # If those attributes exist, aggregate relation-wise propagation.
    candidate_pairs = [
        ("G_go_dict", "G_go_weight_dict"),
        ("G_sim_dict", "G_sim_weight_dict"),
        ("G_go", "G_go_weight"),
    ]
    for edge_attr, weight_attr in candidate_pairs:
        if hasattr(model, edge_attr):
            edge_obj = getattr(model, edge_attr)
            weight_obj = getattr(model, weight_attr, None)
            if isinstance(edge_obj, dict):
                for idx, layer in enumerate(model.sim_layers):
                    outs = []
                    for rel_name, edge_index in edge_obj.items():
                        ew = None
                        if isinstance(weight_obj, dict):
                            ew = weight_obj.get(rel_name)
                        outs.append(layer(pert_global_emb, edge_index, ew))
                    pert_global_emb = torch.stack(outs, dim=0).mean(dim=0)
                    if idx < len(model.sim_layers) - 1:
                        pert_global_emb = pert_global_emb.relu()
                return pert_global_emb

    raise RuntimeError(
        "Cannot find perturbation graph attributes for V2 drug decoder. "
        "Expected model.G_sim/G_sim_weight or relation dictionaries."
    )


def _v2_compute_gnn_tokens(model, batch, drug_node_ids):
    """
    Recompute the GEARS front encoder tokens up to GNN propagation, before the original GEARS decoder.

    Returns:
      gene_tokens: [B, G, H]
      drug_tokens: [B, H]
      ctrl_expr:   [B, G]
    """
    device = _v2_model_device(model)
    num_genes = int(model.num_genes)
    num_graphs = _v2_get_num_graphs_from_batch(batch, num_genes)

    ctrl_expr = to_sample_gene_matrix(batch.x, num_genes, "batch.x").to(device)

    gene_ids = torch.arange(num_genes, device=device).repeat(num_graphs)
    emb = model.gene_emb(gene_ids)
    if hasattr(model, "bn_emb"):
        emb = model.bn_emb(emb)
    base_emb = model.emb_trans(emb) if hasattr(model, "emb_trans") else emb

    if hasattr(model, "emb_pos"):
        pos_emb = model.emb_pos(gene_ids)
        pos_emb = _v2_apply_gene_pos_gnn(model, pos_emb)
        base_emb = base_emb + 0.2 * pos_emb

    if hasattr(model, "emb_trans_v2"):
        base_emb = model.emb_trans_v2(base_emb)

    gene_tokens = base_emb.reshape(num_graphs, num_genes, -1)

    pert_ids = torch.arange(int(model.num_perts), device=device)
    pert_global_emb = model.pert_emb(pert_ids)
    pert_global_emb = _v2_apply_perturbation_gnn(model, pert_global_emb)

    H = pert_global_emb.shape[1]
    drug_tokens = torch.zeros((num_graphs, H), device=device, dtype=pert_global_emb.dtype)
    valid_mask = []
    safe_ids = []
    for node_id in drug_node_ids:
        ok = node_id is not None and int(node_id) >= 0 and int(node_id) < int(model.num_perts)
        valid_mask.append(ok)
        safe_ids.append(int(node_id) if ok else 0)
    if any(valid_mask):
        valid_t = torch.tensor(valid_mask, dtype=torch.bool, device=device)
        safe_t = torch.tensor(safe_ids, dtype=torch.long, device=device)
        drug_tokens[valid_t] = pert_global_emb[safe_t[valid_t]]

    return gene_tokens, drug_tokens, ctrl_expr


def install_v2_gnn_drug_attention_decoder(
    model,
    hidden_size: int,
    num_genes: int,
    num_heads: int = 4,
    ffn_hidden: int = 128,
    dropout: float = 0.1,
    use_self_attn: bool = True,
):
    """
    Keep the fixed13 GEARS/GNN front and original gene branch, but replace drug branch decoder.

    Gene samples:
        original fixed13 GEARS forward

    Drug samples:
        GNN gene tokens + GNN drug token -> StateXDiff-inspired attention decoder -> pred_expr
    """
    if not hasattr(model, "v4c_fixed13_condition_to_drug_node"):
        raise RuntimeError(
            "V2 drug decoder requires fixed13 condition->drug node routing. "
            "Please attach V4C Morgan drug embedding before installing V2 decoder."
        )

    old_forward = model.forward
    model.v2_original_forward = old_forward
    model.v2_drug_attention_decoder = V2StateXDiffDrugGeneAttentionDecoder(
        hidden_size=int(hidden_size),
        num_genes=int(num_genes),
        num_heads=int(num_heads),
        ffn_hidden=int(ffn_hidden),
        dropout=float(dropout),
        use_self_attn=bool(use_self_attn),
    ).to(_v2_model_device(model))

    model.v2_route_calls = 0
    model.v2_route_drug_total = 0
    model.v2_route_sample_total = 0

    def _forward_v2(self, batch):
        # Original fixed13 output is still used for gene samples.
        old_out = self.v2_original_forward(batch)
        if isinstance(old_out, tuple):
            old_pred = old_out[0]
            old_extra = old_out[1:]
        else:
            old_pred = old_out
            old_extra = None

        old_pred_mat = to_sample_gene_matrix(old_pred, int(self.num_genes), "old_pred")
        conds = get_conditions_from_batch(batch)
        if len(conds) != old_pred_mat.shape[0]:
            return old_out

        drug_node_ids = [
            _lookup_fixed13_drug_node_id(c, self.v4c_fixed13_condition_to_drug_node)
            for c in conds
        ]
        drug_mask_list = [x is not None for x in drug_node_ids]
        if not any(drug_mask_list):
            return old_out

        gene_tokens, drug_tokens, ctrl_expr = _v2_compute_gnn_tokens(self, batch, drug_node_ids)
        drug_pred_expr = self.v2_drug_attention_decoder(gene_tokens, drug_tokens, ctrl_expr)

        drug_mask = torch.tensor(drug_mask_list, dtype=torch.bool, device=old_pred_mat.device)
        out = old_pred_mat.clone()
        out[drug_mask] = drug_pred_expr.to(out.device, dtype=out.dtype)[drug_mask]

        self.v2_route_calls += 1
        self.v2_route_drug_total += int(drug_mask.sum().detach().cpu())
        self.v2_route_sample_total += int(len(conds))
        if self.v2_route_calls <= 5 or self.v2_route_calls in {50, 100, 200, 500}:
            print(
                f"[V2_ROUTE] call={self.v2_route_calls}, "
                f"drug_routed={int(drug_mask.sum().detach().cpu())}/{len(conds)}, "
                f"cumulative={self.v2_route_drug_total}/{self.v2_route_sample_total}"
            )
            print(f"[V2_ROUTE] condition examples: {conds[:6]}")

        if old_extra is not None:
            return (out, *old_extra)
        return out

    import types
    model.forward = types.MethodType(_forward_v2, model)

    print("\n[V2] Installed StateXDiff-inspired GNN Drug-Gene Attention Decoder")
    print("[V2] gene branch: original fixed13 GEARS decoder")
    print("[V2] drug branch: GNN gene tokens + GNN drug token + paired control -> attention decoder -> delta")
    print(f"[V2] hidden_size={hidden_size}, heads={num_heads}, ffn_hidden={ffn_hidden}, dropout={dropout}, self_attn={use_self_attn}")

    return model


def install_v2_gnn_allbranch_attention_decoder(
    model,
    hidden_size: int,
    num_genes: int,
    num_heads: int = 4,
    ffn_hidden: int = 128,
    dropout: float = 0.1,
    use_self_attn: bool = True,
):
    """
    Replace BOTH gene and drug branches with the same GNN perturbation-gene
    attention decoder, while keeping the aligned GEARS/GNN front encoder.

    For every non-control condition, we route condition -> aligned_idx using
    model.v4c_aligned_condition_to_idx. The perturbation token can be either
    a unified gene node or a unified drug node. This preserves the repaired
    aligned index contract:
        batch.condition -> aligned_idx -> model.pert_emb row -> unified graph node.

    The original GEARS forward is still called first to keep tuple/shape
    compatibility and to provide fallback output for any control/unrouted rows,
    but all valid gene/drug perturbation rows are overwritten by the attention
    decoder output.
    """
    if not hasattr(model, "v4c_aligned_condition_to_idx"):
        raise RuntimeError(
            "All-branch attention decoder requires aligned perturbation routing. "
            "Install aligned perturbation space before installing this decoder."
        )

    old_forward = model.forward
    model.v2_original_forward = old_forward
    model.v2_allbranch_attention_decoder = V2StateXDiffDrugGeneAttentionDecoder(
        hidden_size=int(hidden_size),
        num_genes=int(num_genes),
        num_heads=int(num_heads),
        ffn_hidden=int(ffn_hidden),
        dropout=float(dropout),
        use_self_attn=bool(use_self_attn),
    ).to(_v2_model_device(model))

    model.v2_route_calls = 0
    model.v2_route_gene_total = 0
    model.v2_route_drug_total = 0
    model.v2_route_sample_total = 0

    def _forward_v2_all(self, batch):
        # Keep aligned routing/tuple compatibility from the wrapped GEARS forward.
        old_out = self.v2_original_forward(batch)
        if isinstance(old_out, tuple):
            old_pred = old_out[0]
            old_extra = old_out[1:]
        else:
            old_pred = old_out
            old_extra = None

        old_pred_mat = to_sample_gene_matrix(old_pred, int(self.num_genes), "old_pred")
        conds = get_conditions_from_batch(batch)
        if len(conds) != old_pred_mat.shape[0]:
            return old_out

        cond_to_idx = getattr(self, "v4c_aligned_condition_to_idx", {})
        cond_type = getattr(self, "v4c_aligned_condition_type", {})

        pert_ids = []
        valid_mask_list = []
        type_list = []
        for c in conds:
            cc = _norm_name(c)
            if cc.lower() in {"ctrl", "control"}:
                pert_ids.append(-1)
                valid_mask_list.append(False)
                type_list.append("ctrl")
                continue
            idx = _lookup_aligned_pert_idx(cc, cond_to_idx)
            if idx is None or int(idx) < 0 or int(idx) >= int(self.v4c_aligned_n_unified):
                pert_ids.append(-1)
                valid_mask_list.append(False)
                type_list.append("missing")
                continue
            pert_ids.append(int(idx))
            valid_mask_list.append(True)
            type_list.append(str(cond_type.get(_norm_key(cc), "unknown")))

        if not any(valid_mask_list):
            return old_out

        gene_tokens, pert_tokens, ctrl_expr = _v2_compute_gnn_tokens(self, batch, pert_ids)
        attn_pred_expr = self.v2_allbranch_attention_decoder(gene_tokens, pert_tokens, ctrl_expr)

        route_mask = torch.tensor(valid_mask_list, dtype=torch.bool, device=old_pred_mat.device)
        out = old_pred_mat.clone()
        out[route_mask] = attn_pred_expr.to(out.device, dtype=out.dtype)[route_mask]

        gene_n = sum(1 for ok, t in zip(valid_mask_list, type_list) if ok and t == "gene")
        drug_n = sum(1 for ok, t in zip(valid_mask_list, type_list) if ok and t == "drug")
        self.v2_route_calls += 1
        self.v2_route_gene_total += int(gene_n)
        self.v2_route_drug_total += int(drug_n)
        self.v2_route_sample_total += int(len(conds))
        if self.v2_route_calls <= 5 or self.v2_route_calls in {50, 100, 200, 500}:
            print(
                f"[V2_ALL_ROUTE] call={self.v2_route_calls}, "
                f"gene_routed={gene_n}, drug_routed={drug_n}, total_routed={int(route_mask.sum().detach().cpu())}/{len(conds)}, "
                f"cumulative_gene={self.v2_route_gene_total}, cumulative_drug={self.v2_route_drug_total}, "
                f"samples={self.v2_route_sample_total}"
            )
            print(f"[V2_ALL_ROUTE] condition examples: {conds[:6]}")
            print(f"[V2_ALL_ROUTE] aligned idx examples: {pert_ids[:6]}")

        if old_extra is not None:
            return (out, *old_extra)
        return out

    import types
    model.forward = types.MethodType(_forward_v2_all, model)

    print("\n[V2-ALL] Installed GNN Perturbation-Gene Attention Decoder for BOTH branches")
    print("[V2-ALL] gene branch: aligned gene perturbation token + GNN gene tokens + paired control -> attention decoder")
    print("[V2-ALL] drug branch: aligned drug perturbation token + GNN gene tokens + paired control -> attention decoder")
    print(f"[V2-ALL] hidden_size={hidden_size}, heads={num_heads}, ffn_hidden={ffn_hidden}, dropout={dropout}, self_attn={use_self_attn}")
    return model



def infer_is_drug(cond: str, drug_names: set):
    name = str(cond).replace("+ctrl", "")
    if name.startswith("BRD-") or name.startswith("CMAP-"):
        return True
    if name in drug_names:
        return True
    return False


def make_sample_weights(conds: List[str], n: int, drug_names: set, drug_weight: float, device):
    if len(conds) != n:
        return torch.ones(n, device=device)

    w = []
    for c in conds:
        if infer_is_drug(c, drug_names):
            w.append(float(drug_weight))
        else:
            w.append(1.0)

    return torch.tensor(w, dtype=torch.float32, device=device)


def pearson_flat_np(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    mask = np.isfinite(a) & np.isfinite(b)
    a = a[mask]
    b = b[mask]
    if a.size < 2:
        return float("nan")
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _nanmean(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    return float(arr.mean())


def _weighted_nanmean(values, weights):
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    mask = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if mask.sum() == 0:
        return float("nan")
    return float(np.sum(v[mask] * w[mask]) / np.sum(w[mask]))


def family_metrics(pred_expr, true_expr, ctrl_expr, conds, drug_names):
    """
    Metrics used in V4C.

    flat_delta_pearson:
        把所有样本 × 基因摊平成一个大向量后算 delta Pearson。
        这是辅助诊断指标，不作为 GEARS-like 主指标。

    source_expr_r:
        对每个 condition，先聚合多个样本，得到平均预测表达和平均真实表达；
        然后在 978 个基因上算 Pearson；
        最后对 condition 求平均。
        这个更接近 GEARS 原文 postperturbation expression Pearson。

    source_delta_r:
        对每个 condition，先聚合多个样本，得到平均预测 delta 和平均真实 delta；
        然后在 978 个基因上算 Pearson；
        最后对 condition 求平均。
        这是我们用于 LINCS paired-control 场景的 GEARS-like delta Pearson。
    """
    pred_expr = np.asarray(pred_expr, dtype=np.float64)
    true_expr = np.asarray(true_expr, dtype=np.float64)
    ctrl_expr = np.asarray(ctrl_expr, dtype=np.float64)

    pred_delta = pred_expr - ctrl_expr
    true_delta = true_expr - ctrl_expr

    n_samples = pred_expr.shape[0]

    if conds is None or len(conds) != n_samples:
        conds = [f"sample_{i}" for i in range(n_samples)]

    conds_arr = np.asarray([str(c) for c in conds], dtype=object)

    fam = np.array([
        "drug" if infer_is_drug(c, drug_names) else "gene"
        for c in conds_arr
    ], dtype=object)

    out = {}
    per_condition_rows = []

    for subset in ["all", "gene", "drug"]:
        if subset == "all":
            mask = np.ones(n_samples, dtype=bool)
        else:
            mask = fam == subset

        out[f"{subset}_n"] = int(mask.sum())

        if mask.sum() == 0:
            out[f"{subset}_condition_n"] = 0
            out[f"{subset}_expr_mse"] = float("nan")
            out[f"{subset}_delta_mse"] = float("nan")
            out[f"{subset}_expr_pearson_flat"] = float("nan")
            out[f"{subset}_delta_pearson_flat"] = float("nan")
            out[f"{subset}_source_expr_r"] = float("nan")
            out[f"{subset}_source_delta_r"] = float("nan")
            out[f"{subset}_source_expr_r_weighted_by_n_samples"] = float("nan")
            out[f"{subset}_source_delta_r_weighted_by_n_samples"] = float("nan")
            out[f"{subset}_true_delta_abs_mean"] = float("nan")
            out[f"{subset}_pred_delta_abs_mean"] = float("nan")
            out[f"{subset}_abs_mean_ratio_pred_over_true"] = float("nan")
            out[f"{subset}_source_top20_de_delta_mse"] = float("nan")
            out[f"{subset}_source_top20_de_delta_mse_weighted_by_n_samples"] = float("nan")
            out[f"{subset}_source_delta_mse_nopert"] = float("nan")
            out[f"{subset}_source_delta_mse_norm_to_nopert"] = float("nan")
            out[f"{subset}_source_delta_mse_norm_to_nopert_weighted_by_n_samples"] = float("nan")
            out[f"{subset}_source_top20_de_delta_mse_nopert"] = float("nan")
            out[f"{subset}_source_top20_de_delta_mse_norm_to_nopert"] = float("nan")
            out[f"{subset}_source_top20_de_delta_mse_norm_to_nopert_weighted_by_n_samples"] = float("nan")
            continue

        pred_sub = pred_expr[mask]
        true_sub = true_expr[mask]
        ctrl_sub = ctrl_expr[mask]
        pred_delta_sub = pred_delta[mask]
        true_delta_sub = true_delta[mask]
        cond_sub = conds_arr[mask]

        # sample-level / flat metrics
        out[f"{subset}_expr_mse"] = float(np.mean((pred_sub - true_sub) ** 2))
        out[f"{subset}_delta_mse"] = float(np.mean((pred_delta_sub - true_delta_sub) ** 2))

        out[f"{subset}_expr_pearson_flat"] = pearson_flat_np(pred_sub, true_sub)
        out[f"{subset}_delta_pearson_flat"] = pearson_flat_np(pred_delta_sub, true_delta_sub)

        true_abs = float(np.mean(np.abs(true_delta_sub)))
        pred_abs = float(np.mean(np.abs(pred_delta_sub)))

        out[f"{subset}_true_delta_abs_mean"] = true_abs
        out[f"{subset}_pred_delta_abs_mean"] = pred_abs
        out[f"{subset}_abs_mean_ratio_pred_over_true"] = (
            float(pred_abs / true_abs) if true_abs > 0 else float("nan")
        )

        # condition/source-level metrics
        source_expr_rs = []
        source_delta_rs = []
        source_expr_mses = []
        source_delta_mses = []
        source_delta_mse_noperts = []
        source_delta_mse_norms = []
        source_top20_de_delta_mses = []
        source_top20_de_delta_mse_noperts = []
        source_top20_de_delta_mse_norms = []
        source_ns = []

        for cond in sorted(set(cond_sub.tolist())):
            idx = cond_sub == cond
            cn = int(idx.sum())

            pred_mean = pred_sub[idx].mean(axis=0)
            true_mean = true_sub[idx].mean(axis=0)
            ctrl_mean = ctrl_sub[idx].mean(axis=0)

            pred_delta_mean = pred_mean - ctrl_mean
            true_delta_mean = true_mean - ctrl_mean

            expr_r = pearson_flat_np(pred_mean, true_mean)
            delta_r = pearson_flat_np(pred_delta_mean, true_delta_mean)

            source_expr_rs.append(expr_r)
            source_delta_rs.append(delta_r)
            source_expr_mses.append(float(np.mean((pred_mean - true_mean) ** 2)))
            _source_delta_model_mse = float(np.mean((pred_delta_mean - true_delta_mean) ** 2))
            _source_delta_nopert_mse = float(np.mean((true_delta_mean) ** 2))
            _source_delta_norm = (
                _source_delta_model_mse / (_source_delta_nopert_mse + 1e-12)
                if np.isfinite(_source_delta_nopert_mse) and _source_delta_nopert_mse > 1e-12
                else float("nan")
            )

            source_delta_mses.append(_source_delta_model_mse)
            source_delta_mse_noperts.append(_source_delta_nopert_mse)
            source_delta_mse_norms.append(_source_delta_norm)

            # GEARS-style source-level Top-20 DE MSE.
            # For each condition, choose top 20 genes by |true_delta_mean|,
            # then compute MSE only on these 20 genes.
            k_de = min(20, int(true_delta_mean.shape[0]))
            if k_de > 0:
                top20_idx = np.argsort(np.abs(true_delta_mean))[-k_de:]
                _top20_model_mse = float(
                    np.mean((pred_delta_mean[top20_idx] - true_delta_mean[top20_idx]) ** 2)
                )
                _top20_nopert_mse = float(np.mean((true_delta_mean[top20_idx]) ** 2))
                _top20_norm = (
                    _top20_model_mse / (_top20_nopert_mse + 1e-12)
                    if np.isfinite(_top20_nopert_mse) and _top20_nopert_mse > 1e-12
                    else float("nan")
                )

                source_top20_de_delta_mses.append(_top20_model_mse)
                source_top20_de_delta_mse_noperts.append(_top20_nopert_mse)
                source_top20_de_delta_mse_norms.append(_top20_norm)
            else:
                source_top20_de_delta_mses.append(float("nan"))
                source_top20_de_delta_mse_noperts.append(float("nan"))
                source_top20_de_delta_mse_norms.append(float("nan"))

            source_ns.append(cn)

            if subset in ("gene", "drug"):
                per_condition_rows.append({
                    "subset": str(subset),
                    "source": str(subset),
                    "condition": str(cond),
                    "n_samples": int(cn),
                    "expr_r": float(expr_r) if np.isfinite(expr_r) else float("nan"),
                    "delta_r": float(delta_r) if np.isfinite(delta_r) else float("nan"),
                    "expr_mse": float(np.mean((pred_mean - true_mean) ** 2)),
                    "delta_mse": float(_source_delta_model_mse),
                    "delta_mse_nopert": float(_source_delta_nopert_mse),
                    "delta_mse_norm_to_nopert": float(_source_delta_norm) if np.isfinite(_source_delta_norm) else float("nan"),
                    "top20_de_delta_mse": float(_top20_model_mse) if np.isfinite(_top20_model_mse) else float("nan"),
                    "top20_de_delta_mse_nopert": float(_top20_nopert_mse) if np.isfinite(_top20_nopert_mse) else float("nan"),
                    "top20_de_delta_mse_norm_to_nopert": float(_top20_norm) if np.isfinite(_top20_norm) else float("nan"),
                })

        out[f"{subset}_condition_n"] = int(len(source_ns))

        # 这里的 source_delta_r 就是以前你说的 source_delta_r 口径
        out[f"{subset}_source_expr_r"] = _nanmean(source_expr_rs)
        out[f"{subset}_source_delta_r"] = _nanmean(source_delta_rs)

        out[f"{subset}_source_expr_r_weighted_by_n_samples"] = _weighted_nanmean(source_expr_rs, source_ns)
        out[f"{subset}_source_delta_r_weighted_by_n_samples"] = _weighted_nanmean(source_delta_rs, source_ns)

        out[f"{subset}_source_expr_mse"] = _nanmean(source_expr_mses)
        out[f"{subset}_source_delta_mse"] = _nanmean(source_delta_mses)
        out[f"{subset}_source_delta_mse_nopert"] = _nanmean(source_delta_mse_noperts)
        out[f"{subset}_source_delta_mse_norm_to_nopert"] = _nanmean(source_delta_mse_norms)
        out[f"{subset}_source_delta_mse_norm_to_nopert_weighted_by_n_samples"] = _weighted_nanmean(source_delta_mse_norms, source_ns)

        out[f"{subset}_source_top20_de_delta_mse"] = _nanmean(source_top20_de_delta_mses)
        out[f"{subset}_source_top20_de_delta_mse_weighted_by_n_samples"] = _weighted_nanmean(source_top20_de_delta_mses, source_ns)
        out[f"{subset}_source_top20_de_delta_mse_nopert"] = _nanmean(source_top20_de_delta_mse_noperts)
        out[f"{subset}_source_top20_de_delta_mse_norm_to_nopert"] = _nanmean(source_top20_de_delta_mse_norms)
        out[f"{subset}_source_top20_de_delta_mse_norm_to_nopert_weighted_by_n_samples"] = _weighted_nanmean(source_top20_de_delta_mse_norms, source_ns)

    out["_per_condition_rows"] = per_condition_rows

    return out


@torch.no_grad()
def evaluate(model, loader, device, num_genes, drug_names):
    model.eval()

    pred_list = []
    true_list = []
    ctrl_list = []
    cond_list = []

    for batch in loader:
        batch = batch_to_device(batch, device)

        pred = model(batch)
        if isinstance(pred, tuple):
            pred = pred[0]

        pred = to_sample_gene_matrix(pred, num_genes, "pred")
        y = to_sample_gene_matrix(batch.y, num_genes, "batch.y")
        ctrl = to_sample_gene_matrix(batch.x, num_genes, "batch.x")

        pred_list.append(pred.detach().cpu().numpy())
        true_list.append(y.detach().cpu().numpy())
        ctrl_list.append(ctrl.detach().cpu().numpy())

        conds = get_conditions_from_batch(batch)
        if len(conds) != pred.shape[0]:
            conds = ["unknown"] * pred.shape[0]
        cond_list.extend(conds)

    pred_expr = np.vstack(pred_list)
    true_expr = np.vstack(true_list)
    ctrl_expr = np.vstack(ctrl_list)

    metrics = family_metrics(pred_expr, true_expr, ctrl_expr, cond_list, drug_names)

    # Optional: save per-condition metrics directly during eval.
    # Use env var HPD_PER_CONDITION_OUT_DIR to enable this.
    pc_out_dir = os.environ.get("HPD_PER_CONDITION_OUT_DIR", "")
    pc_rows = metrics.pop("_per_condition_rows", [])
    if pc_out_dir and pc_rows:
        import pandas as pd
        from pathlib import Path

        call_id = getattr(evaluate, "_per_condition_call_id", 0) + 1
        evaluate._per_condition_call_id = call_id

        pc_out_dir = Path(pc_out_dir)
        pc_out_dir.mkdir(parents=True, exist_ok=True)

        pc_csv = pc_out_dir / f"per_condition_eval_call{call_id}.csv"
        pd.DataFrame(pc_rows).to_csv(pc_csv, index=False)
        print(f"[PerCondition] saved {len(pc_rows)} rows to {pc_csv}", flush=True)

    return metrics



def add_macro_branch_metrics(metrics):
    """Add equal-weight gene/drug macro metrics to a metric dict."""
    metric_names = [
        "source_delta_r",
        "source_expr_r",
        "source_delta_r_weighted_by_n_samples",
        "source_expr_r_weighted_by_n_samples",
        "delta_pearson_flat",
        "expr_pearson_flat",
        "delta_mse",
        "expr_mse",
        "source_delta_mse",
        "source_expr_mse",
        "source_top20_de_delta_mse",
        "source_top20_de_delta_mse_weighted_by_n_samples",
        "source_delta_mse_nopert",
        "source_delta_mse_norm_to_nopert",
        "source_delta_mse_norm_to_nopert_weighted_by_n_samples",
        "source_top20_de_delta_mse_nopert",
        "source_top20_de_delta_mse_norm_to_nopert",
        "source_top20_de_delta_mse_norm_to_nopert_weighted_by_n_samples",
        "abs_mean_ratio_pred_over_true",
    ]
    for prefix in ("", "val_"):
        for name in metric_names:
            g_key = f"{prefix}gene_{name}"
            d_key = f"{prefix}drug_{name}"
            m_key = f"{prefix}macro_{name}"
            if g_key not in metrics or d_key not in metrics:
                continue
            try:
                g = float(metrics[g_key])
                d = float(metrics[d_key])
            except Exception:
                continue
            if np.isfinite(g) and np.isfinite(d):
                metrics[m_key] = 0.5 * (g + d)
            else:
                metrics[m_key] = float("nan")
    return metrics

def save_pickle_cpu(obj, path):
    def to_cpu(x):
        if torch.is_tensor(x):
            return x.detach().cpu()
        if isinstance(x, dict):
            return {k: to_cpu(v) for k, v in x.items()}
        if isinstance(x, list):
            return [to_cpu(v) for v in x]
        if isinstance(x, tuple):
            return tuple(to_cpu(v) for v in x)
        return x

    with open(path, "wb") as f:
        pickle.dump(to_cpu(obj), f)


def get_config_from_gears(gears_obj):
    if hasattr(gears_obj, "config"):
        return gears_obj.config
    if hasattr(gears_obj, "model") and hasattr(gears_obj.model, "config"):
        return gears_obj.model.config
    raise RuntimeError("Cannot find config from GEARS object. Please inspect GEARS attributes.")


def get_loaders(pert_data):
    dl = pert_data.dataloader

    train_loader = dl["train_loader"]
    val_loader = dl["val_loader"] if "val_loader" in dl else dl.get("val")
    test_loader = dl["test_loader"] if "test_loader" in dl else dl.get("test")

    if train_loader is None or val_loader is None:
        raise RuntimeError(f"Cannot find train/val loader. dataloader keys = {list(dl.keys())}")

    return train_loader, val_loader, test_loader



def v4c_obs_condition_lookup(adata):
    """Return lookup dictionaries for resolving v4c sample-table drug keys to h5ad condition names."""
    obs = adata.obs.copy()
    condition_col = "condition" if "condition" in obs.columns else None
    if condition_col is None:
        for c in ["condition_name", "pert_name", "perturbation"]:
            if c in obs.columns:
                condition_col = c
                break
    if condition_col is None:
        raise ValueError("adata.obs 中找不到 condition/condition_name/pert_name/perturbation 列，无法构造自定义 split。")

    alias_to_condition = {}
    for _, r in obs.iterrows():
        cond = str(r[condition_col])
        # Always index the actual condition name itself.
        for key in v4c_candidate_keys_from_pert_name(cond):
            alias_to_condition.setdefault(key, cond)

        # Also index drug-related columns when present.
        for c in ["drug_pert_iname_raw", "drug_name", "canonical_drug_key", "pert_name_raw", "condition_name"]:
            if c in obs.columns:
                for tok in v4c_tokenize_drug_keys(r.get(c)):
                    for key in v4c_candidate_keys_from_pert_name(tok):
                        alias_to_condition.setdefault(key, cond)

    sample_index_to_condition = {}
    if "drug_sample_idx" in obs.columns:
        ds = pd.to_numeric(obs["drug_sample_idx"], errors="coerce")
        for idx_val, cond in zip(ds, obs[condition_col].astype(str)):
            if pd.notna(idx_val) and int(idx_val) >= 0:
                sample_index_to_condition.setdefault(int(idx_val), cond)

    return alias_to_condition, sample_index_to_condition, condition_col


def v4c_row_candidate_keys_for_split(row):
    """Candidate drug keys from one v4c sample-table row."""
    values = []
    for c in [
        "condition",
        "condition_name",
        "drug_node_name",
        "canonical_drug_key",
        "raw_drug_keys",
        "matched_graph_drug",
        "matched_graph_keys",
    ]:
        if c in row.index:
            values.extend(v4c_tokenize_drug_keys(row.get(c)))

    out = []
    for v in values:
        out.extend(v4c_candidate_keys_from_pert_name(v))
    return list(dict.fromkeys(out))


def v4c_make_drug_only_split_from_sample(pert_data, dataset_path, v4c_dir, out_dir):
    """Build a real drug-only split for GEARS from the aligned V4C sample table.

    Correctness criterion: sample.delta_expr_index must point to h5ad/pert_data.adata.obs
    rows whose perturbation_type is drug. This avoids the old bug where sample_index
    selected gene rows such as COASY+ctrl.
    """
    sample_path, sample = v4c_read_preferred_sample_table(v4c_dir)

    # Use the on-disk h5ad row order. sample.delta_expr_index was created for
    # dataset_path/perturb_processed.h5ad, not for the possibly filtered/reordered
    # in-memory pert_data.adata object.
    import anndata as ad
    h5ad_path = Path(dataset_path) / "perturb_processed.h5ad"
    if not h5ad_path.exists():
        raise FileNotFoundError(f"Cannot find h5ad for split alignment: {h5ad_path}")
    _adata_for_split = ad.read_h5ad(str(h5ad_path), backed="r")
    obs = _adata_for_split.obs.copy()
    obs_n = int(obs.shape[0])
    if "delta_expr_index" not in sample.columns:
        raise RuntimeError(f"{sample_path} does not have delta_expr_index column.")
    if "condition" not in obs.columns:
        raise RuntimeError("pert_data.adata.obs does not have condition column.")

    split = {"train": [], "val": [], "test": []}
    rows = []
    unmatched = []
    selected_drug_obs_n = 0
    selected_gene_obs_n = 0
    selected_control_obs_n = 0
    sample_used_split_n = 0

    def _safe_int(x):
        try:
            if pd.isna(x):
                return None
            return int(float(x))
        except Exception:
            return None

    for _, r in sample.iterrows():
        s = str(r.get("split", "")).strip().lower()
        if s not in split:
            continue
        sample_used_split_n += 1

        sample_index = _safe_int(r.get("sample_index"))
        delta_expr_index = _safe_int(r.get("delta_expr_index"))
        record = {
            "sample_index": sample_index,
            "delta_expr_index": delta_expr_index,
            "split": s,
            "raw_drug_keys": r.get("raw_drug_keys", ""),
            "canonical_drug_key": r.get("canonical_drug_key", ""),
            "drug_node_name": r.get("drug_node_name", ""),
            "sample_condition": r.get("condition", ""),
        }

        if delta_expr_index is None or delta_expr_index < 0 or delta_expr_index >= obs_n:
            record["unmatched_reason"] = "bad_or_out_of_range_delta_expr_index"
            unmatched.append(record)
            continue

        obs_row = obs.iloc[delta_expr_index]
        obs_ptype = str(obs_row.get("perturbation_type", "")).strip().lower()
        obs_pkind = str(obs_row.get("perturbation_kind", "")).strip().lower()
        obs_pert_type = str(obs_row.get("pert_type", "")).strip().lower()
        obs_condition = str(obs_row.get("condition", "")).strip()

        if obs_ptype == "drug":
            selected_drug_obs_n += 1
        elif obs_ptype == "gene" or obs_pkind == "gene":
            selected_gene_obs_n += 1
        elif obs_pkind == "control" or obs_pert_type.startswith("ctl"):
            selected_control_obs_n += 1

        record.update({
            "obs_row_condition": obs_condition,
            "obs_row_data_source": str(obs_row.get("data_source", "")),
            "obs_row_perturbation_type": str(obs_row.get("perturbation_type", "")),
            "obs_row_perturbation_kind": str(obs_row.get("perturbation_kind", "")),
            "obs_row_pert_type": str(obs_row.get("pert_type", "")),
        })

        if obs_ptype != "drug":
            record["unmatched_reason"] = "delta_expr_index_not_drug_obs"
            unmatched.append(record)
            continue
        if not obs_condition or obs_condition.lower() == "nan":
            record["unmatched_reason"] = "empty_obs_condition"
            unmatched.append(record)
            continue

        record.update({"resolved_condition": obs_condition, "match_source": "delta_expr_index_to_drug_obs_condition"})
        split[s].append(obs_condition)
        rows.append(record)

    # deduplicate and remove overlaps, with train > val > test priority
    split = {k: list(dict.fromkeys(v)) for k, v in split.items()}
    train_set = set(split["train"])
    val_set = set(split["val"]) - train_set
    test_set = set(split["test"]) - train_set - val_set
    split = {"train": sorted(train_set), "val": sorted(val_set), "test": sorted(test_set)}

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pkl = out_dir / "custom_split_v4c_drug_only_from_step66.pkl"
    out_csv = out_dir / "custom_split_v4c_drug_only_resolved_rows.csv"
    out_bad = out_dir / "custom_split_v4c_drug_only_unmatched_rows.csv"
    out_json = out_dir / "custom_split_v4c_drug_only_summary.json"

    rows_df = pd.DataFrame(rows)
    bad_df = pd.DataFrame(unmatched)
    rows_df.to_csv(out_csv, index=False)
    bad_df.to_csv(out_bad, index=False)
    with open(out_pkl, "wb") as f:
        pickle.dump(split, f)

    summary = {
        "task": "drug",
        "sample_table": str(sample_path),
        "resolve_priority": "delta_expr_index -> h5ad.obs drug condition",
        "out_pkl": str(out_pkl),
        "sample_rows": int(len(sample)),
        "sample_used_split_n": int(sample_used_split_n),
        "sample_ignored_split_n": int(len(sample) - sample_used_split_n),
        "resolved_row_n": int(len(rows)),
        "unmatched_row_n": int(len(unmatched)),
        "selected_drug_obs_n": int(selected_drug_obs_n),
        "selected_gene_obs_n": int(selected_gene_obs_n),
        "selected_control_obs_n": int(selected_control_obs_n),
        "split_counts_unique_conditions": {k: int(len(v)) for k, v in split.items()},
        "match_source_counts": rows_df["match_source"].value_counts(dropna=False).to_dict() if not rows_df.empty else {},
        "obs_row_perturbation_type_counts": rows_df["obs_row_perturbation_type"].astype(str).value_counts(dropna=False).to_dict() if not rows_df.empty else {},
        "preview": {k: split[k][:10] for k in split},
    }
    _dump_json_safe(summary, out_json)

    print("\n[V4C_TASK=drug] built drug-only custom split from aligned delta_expr_index")
    print(json.dumps(_json_safe_obj(summary), ensure_ascii=False, indent=2))

    # Only train/val/test rows are used for drug-only split. The aligned step66 table
    # may contain a few rows with split='unknown' that should be ignored here.
    # Therefore selected_drug_obs_n should match sample_used_split_n, not len(sample).
    if selected_drug_obs_n != sample_used_split_n or selected_gene_obs_n != 0:
        raise RuntimeError(
            "drug-only split check failed: "
            f"selected_drug_obs_n={selected_drug_obs_n}, sample_used_split_n={sample_used_split_n}, "
            f"sample_rows={len(sample)}, ignored_unknown_or_other_split={len(sample) - sample_used_split_n}, "
            f"selected_gene_obs_n={selected_gene_obs_n}. Check {out_csv} and {out_bad}."
        )
    if sum(len(v) for v in split.values()) == 0:
        raise RuntimeError("没有解析到任何药物 condition。")
    print(
        f"[V4C_TASK=drug][PASS] delta_expr_index selects drug rows in {h5ad_path}: "
        f"{selected_drug_obs_n} / {sample_used_split_n} used split rows; "
        f"ignored {len(sample) - sample_used_split_n} non-train/val/test rows"
    )
    return str(out_pkl)

def v4c_make_gene_only_split_from_existing(pert_data, split_dict_path, out_dir):
    """Filter an existing custom split to gene perturbations only when requested."""
    if not split_dict_path:
        raise ValueError("--v4c_task gene 需要 --split_dict_path")
    with open(split_dict_path, "rb") as f:
        old = pickle.load(f)

    obs = pert_data.adata.obs.copy()
    if "condition" not in obs.columns:
        raise ValueError("adata.obs 中没有 condition 列，无法构造 gene-only split。")

    gene_conditions = set()
    if "perturbation_kind" in obs.columns:
        m = obs["perturbation_kind"].astype(str).str.lower().eq("gene")
        gene_conditions |= set(obs.loc[m, "condition"].astype(str))
    if "perturbation_type" in obs.columns:
        m = obs["perturbation_type"].astype(str).str.lower().eq("gene")
        gene_conditions |= set(obs.loc[m, "condition"].astype(str))

    if not gene_conditions:
        # Conservative fallback: exclude BRD/CMAP drug-like names.
        for c in obs["condition"].astype(str).unique():
            k = c.lower()
            if ("brd-" not in k) and ("cmap-" not in k):
                gene_conditions.add(c)

    new = {k: [x for x in old.get(k, []) if str(x) in gene_conditions] for k in ["train", "val", "test"]}

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pkl = out_dir / "custom_split_v4c_gene_only_from_existing.pkl"
    with open(out_pkl, "wb") as f:
        pickle.dump(new, f)

    summary = {
        "task": "gene",
        "source_split": str(split_dict_path),
        "out_pkl": str(out_pkl),
        "split_counts": {k: len(v) for k, v in new.items()},
        "preview": {k: new[k][:10] for k in new},
    }
    with open(out_dir / "custom_split_v4c_gene_only_summary.json", "w", encoding="utf-8") as f:
        json.dump(_json_safe_obj(summary), f, ensure_ascii=False, indent=2)
    print("\n[V4C_TASK=gene] built gene-only custom split")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    return str(out_pkl)




def audit_v5_optimizer_params(model, optimizer):
    """
    Check whether V5 relation-gated graph parameters are included in optimizer.
    """
    opt_param_ids = set()
    for group in optimizer.param_groups:
        for param in group.get("params", []):
            opt_param_ids.add(id(param))

    rows = []
    total = 0
    in_opt = 0

    for name, param in model.named_parameters():
        if ("v5_rel_gnn" in name) or ("v6_gene2vec_encoder" in name):
            total += 1
            yes = id(param) in opt_param_ids
            in_opt += int(yes)
            rows.append((name, tuple(param.shape), bool(param.requires_grad), yes))

    print("[V5_OPT_AUDIT] v5_rel_gnn parameter count:", total)
    print("[V5_OPT_AUDIT] v5_rel_gnn parameters in optimizer:", in_opt, "/", total)

    for name, shape, requires_grad, yes in rows:
        print(
            f"[V5_OPT_AUDIT] {name} "
            f"shape={shape} requires_grad={requires_grad} in_optimizer={yes}"
        )




def _patch_v6f_decoder_ablation_forward(model, disable_ctrl_projection=False, disable_pert_gene_interaction=False):
    """
    V6F ablation patch.

    disable_ctrl_projection:
        Zero ctrl_expr before decoder, removing sample-specific control information.

    disable_pert_gene_interaction:
        Zero perturbation token before decoder, removing perturbation-gene interaction.
    """
    if not disable_ctrl_projection and not disable_pert_gene_interaction:
        return 0

    import torch

    patched = 0
    for module_name, module in model.named_modules():
        cls_name = module.__class__.__name__
        if "AttentionDecoder" not in cls_name:
            continue

        old_forward = module.forward

        def wrapped_forward(*f_args, __old_forward=old_forward, **f_kwargs):
            f_args = list(f_args)

            # Expected decoder forward:
            #   gene_tokens, pert/drug_tokens, ctrl_expr
            if disable_pert_gene_interaction:
                if len(f_args) >= 2 and torch.is_tensor(f_args[1]):
                    f_args[1] = torch.zeros_like(f_args[1])
                elif "drug_tokens" in f_kwargs and torch.is_tensor(f_kwargs["drug_tokens"]):
                    f_kwargs["drug_tokens"] = torch.zeros_like(f_kwargs["drug_tokens"])
                elif "pert_tokens" in f_kwargs and torch.is_tensor(f_kwargs["pert_tokens"]):
                    f_kwargs["pert_tokens"] = torch.zeros_like(f_kwargs["pert_tokens"])

            if disable_ctrl_projection:
                if len(f_args) >= 3 and torch.is_tensor(f_args[2]):
                    f_args[2] = torch.zeros_like(f_args[2])
                elif "ctrl_expr" in f_kwargs and torch.is_tensor(f_kwargs["ctrl_expr"]):
                    f_kwargs["ctrl_expr"] = torch.zeros_like(f_kwargs["ctrl_expr"])
                elif "control_expr" in f_kwargs and torch.is_tensor(f_kwargs["control_expr"]):
                    f_kwargs["control_expr"] = torch.zeros_like(f_kwargs["control_expr"])

            return __old_forward(*f_args, **f_kwargs)

        module.forward = wrapped_forward
        patched += 1
        print(f"[V6F_ABLATION] patched decoder module: {module_name} ({cls_name})")

    if patched == 0:
        print("[V6F_ABLATION][WARN] no AttentionDecoder module was patched")

    print(
        f"[V6F_ABLATION] disable_ctrl_projection={disable_ctrl_projection}, "
        f"disable_pert_gene_interaction={disable_pert_gene_interaction}, patched={patched}"
    )
    return patched



def _force_graph_aware_pert_emb_forward(model):
    """
    Force model.pert_emb.forward to apply V5 relation-aware graph propagation.

    Raw embedding:
        base / Morgan / Gene2Vec embedding

    Graph embedding:
        v5_rel_gnn(raw_all_embeddings, rel_graph_dict)

    Then return graph-enhanced rows for unified graph nodes.
    """
    import torch
    import types

    emb = getattr(model, "pert_emb", None)
    if emb is None:
        print("[V5_FORCE_GRAPH][WARN] model has no pert_emb")
        return 0

    if getattr(emb, "_force_graph_forward_installed", False):
        print("[V5_FORCE_GRAPH] already installed")
        return 1

    if not hasattr(emb, "v5_rel_gnn") or emb.v5_rel_gnn is None:
        print("[V5_FORCE_GRAPH][WARN] pert_emb has no active v5_rel_gnn")
        return 0

    if not hasattr(emb, "rel_graph_dict") or emb.rel_graph_dict is None or len(emb.rel_graph_dict) == 0:
        print("[V5_FORCE_GRAPH][WARN] pert_emb has no rel_graph_dict")
        return 0

    # Prefer explicit raw forward if available; otherwise use current forward as raw.
    if hasattr(emb, "_raw_forward"):
        raw_forward = emb._raw_forward
        print("[V5_FORCE_GRAPH] using existing emb._raw_forward as raw embedding")
    else:
        raw_forward = emb.forward
        print("[V5_FORCE_GRAPH] using existing emb.forward as raw embedding")

    emb._force_graph_raw_forward = raw_forward
    emb._force_graph_debug_printed = False

    def graph_forward(self, idx):
        idx = torch.as_tensor(idx, device=self.base_emb.weight.device, dtype=torch.long)
        original_shape = idx.shape
        flat = idx.reshape(-1)

        # Raw output for requested rows.
        raw_out = self._force_graph_raw_forward(idx)
        raw_flat = raw_out.reshape(-1, self.embedding_dim)

        if self.v5_rel_gnn is None or self.rel_graph_dict is None or len(self.rel_graph_dict) == 0:
            return raw_out

        # Compute graph-enhanced embedding for all perturbation rows once per forward.
        all_idx = torch.arange(self.num_embeddings, device=self.base_emb.weight.device, dtype=torch.long)
        all_raw = self._force_graph_raw_forward(all_idx)
        all_graph = self.v5_rel_gnn(all_raw, self.rel_graph_dict)

        # Only rows covered by unified graph should be replaced by graph output.
        max_node = -1
        for rel_obj in self.rel_graph_dict.values():
            e = rel_obj["edge_index"]
            if e.numel() > 0:
                max_node = max(max_node, int(e.max()))
        graph_n = max_node + 1

        out_flat = raw_flat.clone()
        valid = (flat >= 0) & (flat < self.num_embeddings) & (flat < graph_n)
        if valid.any():
            out_flat[valid] = all_graph[flat[valid]]

        if not self._force_graph_debug_printed:
            with torch.no_grad():
                n = min(graph_n, all_raw.shape[0])
                diff = all_graph[:n] - all_raw[:n]
                raw_norm = float(all_raw[:n].norm().detach().cpu())
                diff_norm = float(diff.norm().detach().cpu())
                rel = diff_norm / (raw_norm + 1e-12)
                print(
                    f"[V5_FORCE_GRAPH] ACTIVE: graph_n={graph_n}, "
                    f"requested={int(flat.numel())}, valid_graph_rows={int(valid.sum())}, "
                    f"raw_norm={raw_norm:.6f}, diff_norm={diff_norm:.6f}, "
                    f"relative_diff={rel:.6f}"
                )
                try:
                    print("[V5_FORCE_GRAPH] gate_info:", self.v5_rel_gnn.get_gate_info())
                except Exception as e:
                    print("[V5_FORCE_GRAPH] gate_info failed:", e)
            self._force_graph_debug_printed = True

        return out_flat.reshape(*original_shape, self.embedding_dim)

    emb.forward = types.MethodType(graph_forward, emb)
    emb._force_graph_forward_installed = True

    print("[V5_FORCE_GRAPH] installed graph-aware pert_emb.forward")
    return 1


def main(args, *, before_training=None):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() and "cuda" in args.device else "cpu")
    print("[INFO] device:", device)

    with open(out_dir / "train_args.json", "w", encoding="utf-8") as f:
        json.dump(_json_safe_obj(vars(args)), f, ensure_ascii=False, indent=2)

    drug_names = load_drug_names(args.unified_nodes_csv)
    print("[INFO] drug node count:", len(drug_names))

    G_go, G_go_weight = load_rel_graph(args.rel_graph_pt)

    # V5: keep relation dictionary for relation-aware gated graph propagation.
    # The old merged graph is still loaded for compatibility, but V5 training should set
    # --num_go_gnn_layers 0 to disable the original merged-edge perturbation GNN.
    global V5_REL_GRAPH_DICT, V5_REL_GRAPH_LAYERS, V5_GATE_INIT, V5_GRAPH_DROPOUT
    if getattr(args, "v5_relation_gated", False):
        V5_REL_GRAPH_DICT = load_rel_graph_dict(args.rel_graph_pt)
        V5_REL_GRAPH_LAYERS = int(getattr(args, "v5_rel_graph_layers", 1))
        V5_GATE_INIT = float(getattr(args, "v5_gate_init", -3.0))
        V5_GRAPH_DROPOUT = float(getattr(args, "v5_graph_dropout", 0.0))
        print("[V5] relation-aware gated graph enabled")
        print("[V5] layers:", V5_REL_GRAPH_LAYERS, "gate_init:", V5_GATE_INIT, "dropout:", V5_GRAPH_DROPOUT)
    else:
        V5_REL_GRAPH_DICT = None
        V5_REL_GRAPH_LAYERS = 0
        print("[V5] relation-aware gated graph disabled")

    # V6F: load aligned Gene2Vec matrix if provided.
    global V6_GENE2VEC_MATRIX, V6_GENE2VEC_MASK, V6_GENE2VEC_DIM, V6_GENE2VEC_MODE, V6_GENE2VEC_DROPOUT
    if getattr(args, "v6_gene2vec_matrix_npy", None):
        import numpy as _np
        g2v_arr = _np.load(args.v6_gene2vec_matrix_npy).astype("float32")
        V6_GENE2VEC_MATRIX = torch.from_numpy(g2v_arr).float()
        V6_GENE2VEC_DIM = int(g2v_arr.shape[1])
        V6_GENE2VEC_MODE = str(getattr(args, "v6_gene2vec_mode", "replace"))
        V6_GENE2VEC_DROPOUT = float(getattr(args, "v6_gene2vec_dropout", 0.0))

        if getattr(args, "v6_gene2vec_mask_npy", None):
            mask_arr = _np.load(args.v6_gene2vec_mask_npy).astype("int64")
            V6_GENE2VEC_MASK = torch.from_numpy(mask_arr).long()
        else:
            V6_GENE2VEC_MASK = torch.ones(g2v_arr.shape[0], dtype=torch.long)

        print(
            f"[V6F] loaded Gene2Vec matrix: shape={g2v_arr.shape}, "
            f"mask_sum={int(V6_GENE2VEC_MASK.sum())}, "
            f"mode={V6_GENE2VEC_MODE}"
        )
    else:
        V6_GENE2VEC_MATRIX = None
        V6_GENE2VEC_MASK = None
        V6_GENE2VEC_DIM = 0
        print("[V6F] no Gene2Vec matrix provided")

    G_coexpress, G_coexpress_weight = load_simple_graph(args.gene_graph_pt)

    pert_data = PertDataUnifiedV4BPairedCtrl(data_path=args.gears_data_root)
    pert_data.load(data_path=args.dataset_path)

    if "non_zeros_gene_idx" not in pert_data.adata.uns:
        print("[INFO] Force non_zeros_gene_idx = all genes for every condition.")
        all_idx = np.arange(pert_data.adata.n_vars, dtype=int)
        nz = {}

        if "condition_name" in pert_data.adata.obs.columns:
            for x in pert_data.adata.obs["condition_name"].astype(str).unique().tolist():
                nz[x] = all_idx.copy()

        if "condition" in pert_data.adata.obs.columns:
            for x in pert_data.adata.obs["condition"].astype(str).unique().tolist():
                nz[x] = all_idx.copy()

        pert_data.adata.uns["non_zeros_gene_idx"] = nz

    # Optional task-specific split.
    # `--v4c_task drug` is the key fix for the drug experiment: build a split from the
    # final v4c drug sample table instead of accidentally reusing gene conditions.
    if getattr(args, "v4c_task", "all") == "drug":
        args.split = "custom"
        args.split_dict_path = v4c_make_drug_only_split_from_sample(
            pert_data=pert_data,
            dataset_path=args.dataset_path,
            v4c_dir=args.v4c_dir,
            out_dir=args.out_dir,
        )
    elif getattr(args, "v4c_task", "all") == "gene":
        args.split = "custom"
        args.split_dict_path = v4c_make_gene_only_split_from_existing(
            pert_data=pert_data,
            split_dict_path=args.split_dict_path,
            out_dir=args.out_dir,
        )

    if args.split == "custom":
        pert_data.prepare_split(split="custom", split_dict_path=args.split_dict_path)
    else:
        pert_data.prepare_split(split=args.split, seed=args.seed)

    with open(out_dir / "effective_train_args.json", "w", encoding="utf-8") as f:
        json.dump(_json_safe_obj(vars(args)), f, ensure_ascii=False, indent=2)

    pert_data.get_dataloader(batch_size=args.batch_size, test_batch_size=args.test_batch_size)
    train_loader, val_loader, test_loader = get_loaders(pert_data)

    gears = GEARS(pert_data, device=str(device))
    gears.model_initialize(
        hidden_size=args.hidden_size,
        num_go_gnn_layers=args.num_go_gnn_layers,
        num_gene_gnn_layers=args.num_gene_gnn_layers,
        decoder_hidden_size=args.decoder_hidden_size,
        num_similar_genes_go_graph=args.num_similar_genes_go_graph,
        num_similar_genes_co_express_graph=args.num_similar_genes_co_express_graph,
        coexpress_threshold=args.coexpress_threshold,
        uncertainty=False,
        uncertainty_reg=1.0,
        direction_lambda=args.direction_lambda,
        G_go=G_go,
        G_go_weight=G_go_weight,
        G_coexpress=G_coexpress,
        G_coexpress_weight=G_coexpress_weight,
        no_perturb=False,
        cell_fitness_pred=False,
    )

    model = gears.model.to(device)
    config = get_config_from_gears(gears)
    num_genes = int(config.get("num_genes", pert_data.adata.n_vars))

    if not args.disable_v4c_morgan_drug:
        attached_name, matched_rows, n_pert = attach_v4c_morgan_drug_embedding(
            model=model,
            gears_obj=gears,
            pert_data=pert_data,
            config=config,
            v4c_dir=args.v4c_dir,
            unified_nodes_csv=args.unified_nodes_csv,
            hidden_size=args.hidden_size,
            morgan_hidden=args.v4c_morgan_hidden,
            embedding_name=args.v4c_embedding_name,
            dropout=args.v4c_morgan_dropout,
            scale=args.v4c_morgan_scale,
            out_dir=args.out_dir,
        )

        model = model.to(device)



        _patch_v6f_decoder_ablation_forward(

            model,

            disable_ctrl_projection=bool(getattr(args, "disable_ctrl_projection", False)),

            disable_pert_gene_interaction=bool(getattr(args, "disable_pert_gene_interaction", False)),

        )

        with open(out_dir / "v4c_morgan_attach_info.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "v4c_dir": args.v4c_dir,
                    "attached_embedding_name": attached_name,
                    "matched_pert_emb_rows": matched_rows,
                    "pert_emb_rows": n_pert,
                    "v4c_morgan_hidden": args.v4c_morgan_hidden,
                    "v4c_morgan_dropout": args.v4c_morgan_dropout,
                    "v4c_morgan_scale": args.v4c_morgan_scale,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    decoder_mode = getattr(args, "drug_decoder", "gnn_attention")
    if decoder_mode == "gnn_attention":
        model = install_v2_gnn_drug_attention_decoder(
            model=model,
            hidden_size=args.hidden_size,
            num_genes=num_genes,
            num_heads=args.drug_attn_heads,
            ffn_hidden=args.drug_decoder_ffn_hidden,
            dropout=args.drug_decoder_dropout,
            use_self_attn=(not args.disable_drug_decoder_self_attn),
        )
        model = model.to(device)
        decoder_info = {
            "drug_decoder": "gnn_attention",
            "front_encoder": "aligned_unified_GEARS_GNN",
            "gene_branch": "original_GEARS_decoder",
            "drug_branch": "StateXDiff_inspired_drug_gene_attention_decoder",
            "hidden_size": args.hidden_size,
            "drug_attn_heads": args.drug_attn_heads,
            "drug_decoder_ffn_hidden": args.drug_decoder_ffn_hidden,
            "drug_decoder_dropout": args.drug_decoder_dropout,
            "disable_drug_decoder_self_attn": args.disable_drug_decoder_self_attn,
        }
        with open(out_dir / "v2_drug_decoder_info.json", "w", encoding="utf-8") as f:
            json.dump(decoder_info, f, ensure_ascii=False, indent=2)
    elif decoder_mode == "gnn_attention_all":
        model = install_v2_gnn_allbranch_attention_decoder(
            model=model,
            hidden_size=args.hidden_size,
            num_genes=num_genes,
            num_heads=args.drug_attn_heads,
            ffn_hidden=args.drug_decoder_ffn_hidden,
            dropout=args.drug_decoder_dropout,
            use_self_attn=(not args.disable_drug_decoder_self_attn),
        )
        model = model.to(device)
        decoder_info = {
            "drug_decoder": "gnn_attention_all",
            "front_encoder": "aligned_unified_GEARS_GNN",
            "gene_branch": "GNN_gene_token_plus_aligned_gene_perturbation_token_attention_decoder",
            "drug_branch": "GNN_gene_token_plus_aligned_drug_perturbation_token_attention_decoder",
            "hidden_size": args.hidden_size,
            "drug_attn_heads": args.drug_attn_heads,
            "drug_decoder_ffn_hidden": args.drug_decoder_ffn_hidden,
            "drug_decoder_dropout": args.drug_decoder_dropout,
            "disable_drug_decoder_self_attn": args.disable_drug_decoder_self_attn,
        }
        with open(out_dir / "v2_allbranch_attention_decoder_info.json", "w", encoding="utf-8") as f:
            json.dump(decoder_info, f, ensure_ascii=False, indent=2)
    else:
        print("[V2] drug_decoder=original_gears: keep original GEARS decoder for both gene and drug samples.")

    if not args.disable_alignment_audit:
        audit_aligned_dataloader(
            model=model,
            loaders={"train": train_loader, "val": val_loader, "test": test_loader},
            out_dir=args.out_dir,
            max_batches=args.alignment_audit_max_batches,
        )

    if getattr(args, "alignment_audit_only", False):
        if args.disable_alignment_audit:
            raise RuntimeError("--alignment_audit_only cannot be used together with --disable_alignment_audit")
        print("\n[ALIGNMENT_AUDIT_ONLY] Alignment artifacts were generated successfully. Skip optimizer and training.")
        print(f"[ALIGNMENT_AUDIT_ONLY] Output directory: {out_dir}")
        return

    if str(getattr(args, "eval_only_from_dir", "") or "").strip():
        eval_dir = Path(args.eval_only_from_dir)
        state_path = eval_dir / "model.pt"
        if not state_path.exists():
            raise FileNotFoundError(f"eval_only model.pt not found: {state_path}")

        print(f"\n[EVAL_ONLY] Loading model from: {state_path}")
        state = torch.load(state_path, map_location=device)
        model.load_state_dict(state)

        val_final = evaluate(model, val_loader, device, num_genes, drug_names)
        test_final = evaluate(model, test_loader, device, num_genes, drug_names)
        add_macro_branch_metrics(val_final)
        add_macro_branch_metrics(test_final)

        final = {
            "eval_only_from_dir": str(eval_dir),
            "monitor": args.monitor,
            "val": val_final,
            "test": test_final,
        }

        out_json = out_dir / "top20_eval_summary.json"
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(final, f, ensure_ascii=False, indent=2)

        print("\n[EVAL_ONLY_FINAL]")
        print(json.dumps(final, ensure_ascii=False, indent=2))
        print(f"[EVAL_ONLY] Saved: {out_json}")
        return

    if before_training is not None:
        before_training(model, test_loader, device, num_genes, pert_data)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    if getattr(args, "v5_relation_gated", False):
        audit_v5_optimizer_params(model, optimizer)

    best_score = -1e9
    best_epoch = -1
    bad_epochs = 0
    history = []

    print("\n[INFO] Start custom training")
    print("[INFO] loss = weighted expression MSE + delta cosine loss")
    print("[INFO] drug_loss_weight =", args.drug_loss_weight)
    print("[INFO] delta_cosine_lambda =", args.delta_cosine_lambda)
    print("[INFO] monitor =", args.monitor)

    for epoch in range(1, args.epochs + 1):
        model.train()

        total_loss_sum = 0.0
        total_expr_sum = 0.0
        total_cos_sum = 0.0
        total_n = 0

        for step, batch in enumerate(train_loader, start=1):
            batch = batch_to_device(batch, device)

            pred = model(batch)
            if isinstance(pred, tuple):
                pred = pred[0]

            pred = to_sample_gene_matrix(pred, num_genes, "pred")
            y = to_sample_gene_matrix(batch.y, num_genes, "batch.y")
            ctrl = to_sample_gene_matrix(batch.x, num_genes, "batch.x")

            n = pred.shape[0]
            conds = get_conditions_from_batch(batch)
            weights = make_sample_weights(
                conds=conds,
                n=n,
                drug_names=drug_names,
                drug_weight=args.drug_loss_weight,
                device=device,
            )

            # expression MSE；注意 delta MSE 和这个等价，所以不重复加 delta_mse
            expr_mse_per_sample = ((pred - y) ** 2).mean(dim=1)
            expr_loss = (weights * expr_mse_per_sample).sum() / (weights.sum() + 1e-8)

            pred_delta = pred - ctrl
            true_delta = y - ctrl

            # cosine loss 直接约束 delta 模式/方向
            cos = F.cosine_similarity(pred_delta, true_delta, dim=1, eps=1e-8)
            cos_loss_per_sample = 1.0 - cos
            cos_loss = (weights * cos_loss_per_sample).sum() / (weights.sum() + 1e-8)

            loss = expr_loss + args.delta_cosine_lambda * cos_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            total_loss_sum += float(loss.detach().cpu()) * n
            total_expr_sum += float(expr_loss.detach().cpu()) * n
            total_cos_sum += float(cos_loss.detach().cpu()) * n
            total_n += n

            if step % args.log_every == 0:
                print(
                    f"Epoch {epoch:03d} Step {step:05d} "
                    f"loss={float(loss.detach().cpu()):.4f} "
                    f"expr={float(expr_loss.detach().cpu()):.4f} "
                    f"cos={float(cos_loss.detach().cpu()):.4f}"
                )

        val_metrics = evaluate(model, val_loader, device, num_genes, drug_names)

        record = {
            "epoch": epoch,
            "train_loss": total_loss_sum / max(total_n, 1),
            "train_expr_loss": total_expr_sum / max(total_n, 1),
            "train_cos_loss": total_cos_sum / max(total_n, 1),
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        add_macro_branch_metrics(record)

        history.append(record)

        monitor_value = record.get(args.monitor)
        if monitor_value is None or not np.isfinite(monitor_value):
            raise RuntimeError(f"Monitor {args.monitor} not found or invalid. Available keys: {list(record.keys())}")

        print(
            f"Epoch {epoch:03d} "
            f"train_loss={record['train_loss']:.4f} "
            f"val_all_source_delta_r={record.get('val_all_source_delta_r'):.4f} "
            f"val_gene_source_delta_r={record.get('val_gene_source_delta_r'):.4f} "
            f"val_drug_source_delta_r={record.get('val_drug_source_delta_r'):.4f} "
            f"val_drug_mse={record.get('val_drug_expr_mse'):.4f}"
        )

        if monitor_value > best_score:
            best_score = float(monitor_value)
            best_epoch = epoch
            bad_epochs = 0

            torch.save(model.state_dict(), out_dir / "model.pt")
            config = get_config_from_gears(gears)
            save_pickle_cpu(config, out_dir / "config.pkl")

            with open(out_dir / "best_epoch.txt", "w", encoding="utf-8") as f:
                f.write(str(best_epoch))

            print(f"[BEST] epoch={best_epoch}, {args.monitor}={best_score:.6f}")
        else:
            bad_epochs += 1
            print(f"[EARLY] bad_epochs={bad_epochs}/{args.patience}")

        with open(out_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "best_epoch": best_epoch,
                    "best_score": best_score,
                    "monitor": args.monitor,
                    "history": history,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        if bad_epochs >= args.patience:
            print(f"[STOP] early stopping at epoch {epoch}")
            break

    print("\n[INFO] Loading best model for final test")
    state = torch.load(out_dir / "model.pt", map_location=device)
    model.load_state_dict(state)

    val_final = evaluate(model, val_loader, device, num_genes, drug_names)
    test_final = evaluate(model, test_loader, device, num_genes, drug_names)
    add_macro_branch_metrics(val_final)
    add_macro_branch_metrics(test_final)

    final = {
        "best_epoch": best_epoch,
        "best_score": best_score,
        "monitor": args.monitor,
        "val": val_final,
        "test": test_final,
    }

    with open(out_dir / "final_eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)

    print("\n[FINAL]")
    print(json.dumps(final, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()

    ap.add_argument("--gears_data_root", required=True)
    ap.add_argument("--dataset_path", required=True)
    ap.add_argument("--unified_nodes_csv", required=True)
    ap.add_argument("--rel_graph_pt", required=True)
    ap.add_argument("--gene_graph_pt", required=True)
    ap.add_argument("--split", default="custom")
    ap.add_argument("--split_dict_path", required=True)
    ap.add_argument("--seed", type=int, default=1)

    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--test_batch_size", type=int, default=128)

    ap.add_argument("--hidden_size", type=int, default=64)
    ap.add_argument("--num_go_gnn_layers", type=int, default=1)
    ap.add_argument("--num_gene_gnn_layers", type=int, default=1)
    ap.add_argument("--decoder_hidden_size", type=int, default=16)
    ap.add_argument("--num_similar_genes_go_graph", type=int, default=20)
    ap.add_argument("--num_similar_genes_co_express_graph", type=int, default=20)
    ap.add_argument("--coexpress_threshold", type=float, default=0.4)
    ap.add_argument("--direction_lambda", type=float, default=0.1)

    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=5e-4)
    ap.add_argument("--grad_clip", type=float, default=5.0)

    ap.add_argument("--drug_loss_weight", type=float, default=5.0)
    ap.add_argument("--delta_cosine_lambda", type=float, default=1.0)

    ap.add_argument("--monitor", default="val_drug_source_delta_r")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--log_every", type=int, default=100)

    ap.add_argument(
        "--v4c_dir",
        default=str(Path(__file__).resolve().parent.parent / "example/features/morgan"),
    )
    ap.add_argument("--disable_v4c_morgan_drug", action="store_true")
    ap.add_argument("--v4c_embedding_name", default="auto")
    ap.add_argument("--v4c_morgan_hidden", type=int, default=256)
    ap.add_argument("--v4c_morgan_dropout", type=float, default=0.1)
    ap.add_argument("--v4c_morgan_scale", type=float, default=1.0)
    ap.add_argument(
        "--v4c_task",
        type=str,
        default="all",
        choices=["all", "drug", "gene"],
        help="Choose which perturbation type to train/evaluate: all, drug, or gene.",
    )

    ap.add_argument(
        "--drug_decoder",
        default="gnn_attention",
        choices=["gnn_attention", "gnn_attention_all", "original_gears"],
        help="Decoder mode. gnn_attention replaces drug branch only; gnn_attention_all replaces both gene and drug branches with the same attention decoder.",
    )
    ap.add_argument("--drug_attn_heads", type=int, default=4)
    ap.add_argument("--drug_decoder_ffn_hidden", type=int, default=128)
    ap.add_argument("--drug_decoder_dropout", type=float, default=0.1)
    ap.add_argument("--disable_drug_decoder_self_attn", action="store_true")

    ap.add_argument("--disable_alignment_audit", action="store_true")
    ap.add_argument("--alignment_audit_max_batches", type=int, default=None, help="Debug only. Default audits all batches.")
    ap.add_argument(
        "--alignment_audit_only",
        action="store_true",
        help="Build the aligned perturbation space and run the full dataloader alignment audit, then exit before training.",
    )

    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--eval_only_from_dir", default="", help="Load model.pt from this run directory and only re-evaluate metrics, including Top20 DE MSE.")

    # V5 relation-aware gated heterogeneous graph propagation

    ap.add_argument("--v5_relation_gated", action="store_true",

                        help="Enable V5 relation-aware gated graph propagation inside pert_emb.")

    ap.add_argument("--v5_rel_graph_layers", type=int, default=1,

                        help="Number of relation-specific GCN layers used by V5 gated graph encoder.")

    ap.add_argument("--v5_gate_init", type=float, default=-3.0,

                        help="Initial raw gate value. sigmoid(-3)=0.047, so graph propagation starts weak.")

    ap.add_argument("--v5_graph_dropout", type=float, default=0.0,

                        help="Dropout inside V5 relation-specific graph encoder.")


    # V6F Gene2Vec feature encoder


    ap.add_argument("--v6_gene2vec_matrix_npy", type=str, default=None,


                        help="Aligned Gene2Vec matrix npy, shape [num_unified_nodes, 200].")


    ap.add_argument("--v6_gene2vec_mask_npy", type=str, default=None,


                        help="Aligned Gene2Vec mask npy, shape [num_unified_nodes].")


    ap.add_argument("--v6_gene2vec_mode", type=str, default="replace", choices=["replace", "add"],


                        help="replace: gene with Gene2Vec uses MLP(Gene2Vec); missing genes use trainable fallback. add: base + MLP(Gene2Vec).")


    ap.add_argument("--v6_gene2vec_dropout", type=float, default=0.0,


                        help="Dropout in Gene2Vec encoder.")



    # V6F ablation switches



    ap.add_argument("--disable_ctrl_projection", action="store_true",



                        help="Ablation: remove sample-specific control expression information by zeroing ctrl_expr before decoder.")



    ap.add_argument("--disable_pert_gene_interaction", action="store_true",



                        help="Ablation: remove perturbation-token/gene-token interaction by zeroing perturbation token before decoder.")



    ap.add_argument("--disable_drug_gene_attention", dest="disable_pert_gene_interaction", action="store_true",



                        help="Alias of --disable_pert_gene_interaction for compatibility with old commands.")




    args = ap.parse_args()
    main(args)
