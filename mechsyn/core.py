import math
import pandas as pd
import torch
from pathlib import Path
from .fusion import configure, _mix_instance
from .batches import FoldTables, PackedPathEncoderMixin
from mechsyn.data_manager import FeatureStore
from mechsyn.fast_path_bank import FastPathBank
from mechsyn.models import build_mechsyn
from mechsyn.train_manager import MechSynTrainer
from mechsyn.utils import get_logger, set_seed

class FoldDataset:
    """Load explicit frozen rows, without silently dropping or reordering records."""

    def __init__(self, file, store, endpoint, dbids):
        self.df = pd.read_csv(file, dtype={"Drug1_CID": str, "Drug2_CID": str, "DepMap_ID": str})
        self.feature_store = store
        self.task_col = endpoint
        self.task_type = "regression"
        self._drug1_id_col, self._drug2_id_col = "Drug1_CID", "Drug2_CID"
        self._has_dbid = True
        for i in (1, 2):
            cid = self.df[f"Drug{i}_CID"]
            self.df[f"Drug{i}_DBID"] = cid.map(dbids).fillna(cid)
        if self.df.empty or not self.df[endpoint].map(math.isfinite).all():
            raise ValueError(f"Invalid regression labels in {file}")


def get_data(plan, entry, store, dbids):
    data = {}
    for role, spec in entry["files"].items():
        path = Path(plan["root"]) / spec["path"]
        data[role] = FoldDataset(path, store, entry["endpoint"], dbids)
    if entry["split"] == "SC":
        test = set(data["test"].df.DepMap_ID)
        if test & (set(data["train"].df.DepMap_ID) | set(data["val"].df.DepMap_ID)):
            raise ValueError("SC test contains visible cells")
    return data


def load_pretrain(model, checkpoint_path):
    """Load locked same-fold pretraining CMIB tensors."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = payload.get("model_state_dict", payload)
    model_state = model.state_dict()
    cmib_keys = [key for key in model_state if key.startswith("cmib.")]
    compatible = {
        key: value for key, value in state.items()
        if key in model_state and key.startswith("cmib.")
        and tuple(value.shape) == tuple(model_state[key].shape)
    }
    missing = sorted(set(cmib_keys) - set(compatible))
    if missing:
        raise ValueError(
            f"pretraining checkpoint misses {len(missing)} CMIB tensors; first={missing[:3]}"
        )
    model.load_state_dict(compatible, strict=False)
    return {"loaded_cmib_tensors": len(compatible),
            "checkpoint_epoch": payload.get("epoch")}




