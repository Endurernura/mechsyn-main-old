"""Batch the frozen folds by indexing immutable feature and path tables."""

from dataclasses import fields

import numpy as np
import torch

from mechsyn.schemas import CandidatePathBatch


DRUG_FIELDS = {"gnn": "gnn", "func": "func_pooled", "morgan": "morgan"}


class FoldTables:
    def __init__(self, datasets, store, bank, device):
        drug_ids = sorted({
            cid for data in datasets for key in ("Drug1_CID", "Drug2_CID") for cid in data.df[key]
        })
        cell_ids = sorted({cell for data in datasets for cell in data.df["DepMap_ID"]})
        self.device = device
        self.drug_ids = {cid: index for index, cid in enumerate(drug_ids)}
        self.cell_ids = {cell: index for index, cell in enumerate(cell_ids)}
        drugs = [store.get_drug_features(cid) for cid in drug_ids]
        self.drugs = {
            out: torch.stack([drug[key] for drug in drugs]).to(device)
            for out, key in DRUG_FIELDS.items()
        }
        self.cells = torch.stack([store.get_cell_features(cell) for cell in cell_ids]).to(device)

        pairs = sorted({
            bank.normalize_pair(a, b)
            for data in datasets
            for a, b in zip(data.df["Drug1_DBID"], data.df["Drug2_DBID"])
        } & bank._cache.keys())
        self.pair_ids = {pair: index for index, pair in enumerate(pairs, start=1)}
        entries = [bank._empty_batch, *(bank._cache[pair] for pair in pairs)]
        self.path_counts = np.array([entry.num_paths for entry in entries], dtype=np.int64)
        width = int(self.path_counts.max())
        self.paths = {}
        for field in fields(CandidatePathBatch):
            items = [getattr(entry, field.name) for entry in entries]
            if items[0].ndim == 1:
                table = torch.cat(items)
            else:
                table = items[0].new_zeros((len(items), width, *items[0].shape[2:]))
                for index, item in enumerate(items):
                    table[index, :item.size(1)] = item[0]
            self.paths[field.name] = table.to(device)

    def collate_for(self, dataset, *, metadata=False, activity=False, packed=False):
        return IndexedFold(self, dataset, metadata=metadata, activity=activity, packed=packed)

    def enable_packing(self):
        # The bank stores every valid path before padding, including.
        self.valid_counts = self.paths["path_mask"].sum(dim=1).cpu().numpy()


class IndexedFold:
    def __init__(self, tables, dataset, *, metadata, activity, packed):
        frame = dataset.df
        self.tables = tables
        self.metadata = metadata
        self.activity = activity
        self.packed = packed
        self.a_ids, self.b_ids, self.cell_ids = (
            frame[key].to_numpy() for key in ("Drug1_DBID", "Drug2_DBID", "DepMap_ID")
        )
        self.pairs = [tuple(sorted((a, b))) for a, b in zip(self.a_ids, self.b_ids)]
        self.rows = np.column_stack((
            frame["Drug1_CID"].map(tables.drug_ids).to_numpy(dtype=np.int64),
            frame["Drug2_CID"].map(tables.drug_ids).to_numpy(dtype=np.int64),
            frame["DepMap_ID"].map(tables.cell_ids).to_numpy(dtype=np.int64),
            np.fromiter((tables.pair_ids.get(pair, 0) for pair in self.pairs), dtype=np.int64),
        ))
        self.labels = torch.tensor(frame[dataset.task_col].to_numpy(), dtype=torch.float32,
                                   device=tables.device).unsqueeze(1)

    def __call__(self, indices):
        tables = self.tables
        rows = self.rows[indices]
        width = int(tables.path_counts[rows[:, 3]].max())
        row_ids = torch.as_tensor(np.column_stack((rows, indices)), device=tables.device)
        a, b, cell, pair, row = row_ids.unbind(1)
        paths = CandidatePathBatch(**{
            name: (table[:, :width] if table.ndim > 1 else table).index_select(0, pair)
            for name, table in tables.paths.items()
        })
        if self.packed:
            lengths = tables.valid_counts[rows[:, 3]]
            flat = np.flatnonzero(np.arange(width) < lengths[:, None])
            paths.valid_token_indices = torch.as_tensor(flat, device=tables.device)
        batch = {
            f"drug_{side}_{key}": table.index_select(0, ids)
            for side, ids in (("a", a), ("b", b))
            for key, table in tables.drugs.items()
        }
        batch["cell_expression"] = tables.cells.index_select(0, cell)
        batch["target"] = self.labels.index_select(0, row)
        batch["candidate_paths_override"] = paths
        if self.activity or self.metadata:
            batch["cell_id"] = self.cell_ids[indices].tolist()
        if self.metadata:
            batch["drug_a_id"] = self.a_ids[indices].tolist()
            batch["drug_b_id"] = self.b_ids[indices].tolist()
            batch["stable_row_index"] = indices
            keys = [self.pairs[i] for i in indices]
            batch["normalized_drug_pair"] = batch["path_lookup_pair"] = [f"{a}::{b}" for a, b in keys]
            batch["sample_id"] = [
                f"{index}|{a}|{b}|{cell}"
                for index, (a, b), cell in zip(indices, keys, batch["cell_id"])
            ]
        return batch


class PackedPathEncoderMixin:
    """Apply the original path encoder to valid slots, then restore batch shape."""

    def forward(self, path_batch):
        indices = getattr(path_batch, "valid_token_indices", None)
        if indices is None or indices.numel() == path_batch.path_mask.numel():
            return super().forward(path_batch)
        compact = {
            field.name: getattr(path_batch, field.name).flatten(0, 1)
                        .index_select(0, indices).unsqueeze(0)
            for field in fields(CandidatePathBatch) if field.name != "has_any_path"
        }
        compact["has_any_path"] = path_batch.has_any_path.new_ones(1)
        tokens = super().forward(CandidatePathBatch(**compact)).squeeze(0)
        dense = tokens.new_zeros((path_batch.path_mask.numel(), tokens.size(-1)))
        return dense.index_copy_(0, indices, tokens).view(path_batch.batch_size, path_batch.num_paths, -1)
