"""Validate locally generated arrays before training."""
import torch
import numpy as np


def read_arrays(path, dimensions):
    with np.load(path, allow_pickle=False) as source:
        keys = source["ids"].astype(str).tolist()
        if not keys or len(set(keys)) != len(keys):
            raise ValueError(f"Missing or repeated identifiers in {path}")
        arrays = {}
        for name, size in dimensions.items():
            values = source[name].astype(np.float32)
            if values.shape != (len(keys), size) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {name} array in {path}")
            arrays[name] = torch.from_numpy(values)
    return {key: {name: x[i] for name, x in arrays.items()} for i, key in enumerate(keys)}


class FeatureStore:
    def __init__(self, drugs, cells):
        self.drug_cache = read_arrays(drugs, {"gnn": 256, "func_pooled": 256, "morgan": 1024})
        self.cell_cache = read_arrays(cells, {"expression": 512})

    def get_drug_features(self, drug_id):
        return self.drug_cache[drug_id]

    def get_cell_features(self, cell_id):
        return self.cell_cache[cell_id]["expression"]
