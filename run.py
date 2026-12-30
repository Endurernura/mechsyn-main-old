"""Train MechSyn or evaluate locally trained models."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from mechsyn import core as c

ROOT = Path(__file__).resolve().parent
tasks = {}
for dataset, endpoint in [("drugcombdb", "Bliss"), ("almanac", "Score")]:
    for split in ("STD", "SC"):
        for fold in range(5):
            key = f"{dataset}_{split}_{fold}"
            tasks[key] = dict(dataset=dataset, endpoint=endpoint, split=split, fold=fold,
                              files={r: {"path": f"splits/{key}/{r}.csv"} for r in ("train","val","test")})
plan = {"tasks": tasks, "root": ROOT / "inputs"}
assets = dict(config=ROOT/"config.yaml", drug_features=ROOT/"inputs/drugs.npz",
              cell_features=ROOT/"inputs/cells.npz", path_bank=ROOT/"inputs/paths.jsonl",
              id_map=ROOT/"inputs/mapping.csv")


def setup(task, device, pretrain=False):
    entry = plan["tasks"][task]
    cfg = yaml.safe_load(assets["config"].read_text())
    seed = cfg["seed"] + entry["fold"]
    c.set_seed(seed)
    cfg["task"].update(target=entry["endpoint"], dataset=entry["dataset"])
    store = c.FeatureStore(assets["drug_features"], assets["cell_features"])
    if not store.drug_cache or not store.cell_cache:
        raise RuntimeError("Missing feature caches")
    mapping = pd.read_csv(assets["id_map"], dtype=str).dropna().drop_duplicates()
    if mapping.CID.duplicated().any():
        raise ValueError("Supply one unambiguous DrugBank identifier per CID")
    data = c.get_data(plan, entry, store, dict(zip(mapping.CID, mapping.DBID)))
    if not pretrain and not assets["path_bank"].is_file():
        raise FileNotFoundError(assets["path_bank"])
    bank = c.FastPathBank(None if pretrain else assets["path_bank"])
    c.set_seed(seed)
    tables = c.FoldTables(data.values(), store, bank, device)
    tables.enable_packing()
    if not pretrain and not tables.pair_ids:
        raise ValueError("No drug pair matched the pathway file. Check mapping.csv and path identifiers.")
    loaders = {role: DataLoader(range(len(ds.df)), batch_size=cfg["training"]["batch_size"],
                 shuffle=role=="train", generator=torch.Generator().manual_seed(seed),
                 collate_fn=tables.collate_for(ds, metadata=role=="test", packed=True))
               for role,ds in data.items()}
    model = c.build_mechsyn(cfg, bank)
    if not pretrain:
        c.configure(model, cfg["model"])
        c._mix_instance(model.path_encoder, c.PackedPathEncoderMixin)
    return model, cfg, loaders, tables, data


def fit(task, device, path, pretrain):
    model, cfg, loaders, _, data = setup(task, device, pretrain)
    dest = path / ("pretrain" if pretrain else "joint")
    dest.mkdir(parents=True, exist_ok=False)
    cfg["output"] = {"checkpoint_dir": str(dest)}
    trainer = c.MechSynTrainer(model, cfg, device=device,
              logger=c.get_logger(log_dir=str(dest), name=dest.name, tensorboard=False))
    if pretrain:
        trainer.loss_fn.lambda_base = 0.
        trainer.pretrain(loaders["train"], loaders["val"])
    else:
        c.load_pretrain(model, path / "pretrain/best.ckpt")
        trainer.train_joint(loaders["train"], loaders["val"])


def pair(df):
    return pd.Series([tuple(sorted(t)) for t in zip(df.Drug1_CID, df.Drug2_CID)], index=df.index)


@torch.inference_mode()
def evaluate(task, device, path, weights):
    model, cfg, loaders, tables, data = setup(task, device)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["model_state_dict"])
    model.to(device).eval()
    ep = cfg["task"]["target"]
    train = data["train"].df
    sc = plan["tasks"][task]["split"] == "SC"
    if sc:
        cells = sorted(train.DepMap_ID.unique())
        mean = tables.cells[[tables.cell_ids[i] for i in cells]].mean(0)
        lookup = train.groupby(pair(train))[ep].mean()
        def anchor(role):
            return pair(data[role].df).map(lookup).fillna(train[ep].mean()).to_numpy()

    def predict(role):
        out = []
        for batch in loaders[role]:
            if sc:
                batch["cell_expression"] = mean.expand_as(batch["cell_expression"])
            out.append(model(batch).y_hat.flatten().cpu().numpy())
        return np.concatenate(out).astype(float)

    alpha = None
    if sc:
        b = anchor("val")
        delta = predict("val") - b
        denom = delta @ delta
        alpha = float(np.clip(delta @ (data["val"].df[ep].to_numpy()-b) / denom, 0, 1)) if denom else 0.
    pred = predict("test")
    if sc:
        b = anchor("test")
        pred = b + alpha * (pred-b)
    df = data["test"].df
    y = df[ep].to_numpy()
    if not np.isfinite(pred).all() or len(y)!=len(pred):
        raise ValueError(task)
    path.mkdir(parents=True, exist_ok=True)
    df[["Drug1_CID","Drug2_CID","DepMap_ID"]].assign(y_true=y,y_pred=pred).to_csv(path/"test.csv",index=False)
    return dict(task=task, scene=task.rsplit("_",1)[0], alpha=alpha,
                rmse=np.sqrt(np.mean((pred-y)**2)), r2=1-np.sum((pred-y)**2)/np.sum((y-y.mean())**2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["evaluate","train"])
    parser.add_argument("--task", choices=sorted(plan["tasks"]))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    args = parser.parse_args()
    torch.set_num_threads(6)
    root = args.output / args.mode
    rows = []
    for task in ([args.task] if args.task else sorted(plan["tasks"])):
        path = root / task
        weights = args.output / "train" / task / "joint/best.ckpt"
        if args.mode == "train":
            fit(task,args.device,path,True)
            fit(task,args.device,path,False)
            weights = path / "joint/best.ckpt"
        row = evaluate(task,args.device,path,weights)
        print(row,flush=True)
        rows.append(row)
    if not args.task:
        df = pd.DataFrame(rows)
        df.to_csv(root/"metrics.csv",index=False)
        summary = df.groupby("scene")[["rmse","r2"]].agg(["mean","std"])
        summary.to_csv(root/"summary.csv")
        print(summary)
