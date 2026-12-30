"""Create local inputs from user-supplied, harmonized tables."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold, train_test_split

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"


def split(dataset, source, seed=42):
    endpoint = {"almanac": "Score", "drugcombdb": "Bliss"}[dataset]
    ids = ["Drug1_CID", "Drug2_CID", "DepMap_ID"]
    df = pd.read_csv(source, dtype=str)[ids + [endpoint]]
    df[endpoint] = pd.to_numeric(df[endpoint], errors="coerce")
    df = df.dropna().loc[lambda x: np.isfinite(x[endpoint])].reset_index(drop=True)
    for split_name in ("STD", "SC"):
        units = np.arange(len(df)) if split_name == "STD" else df.DepMap_ID.unique()
        for i, (pool, held) in enumerate(KFold(5, shuffle=True, random_state=seed).split(units)):
            if split_name == "SC":
                mask = df.DepMap_ID.isin(units[held])
                pool, held = np.flatnonzero(~mask), np.flatnonzero(mask)
            train, val = train_test_split(pool, test_size=0.2, random_state=seed+i)
            dest = INPUT / "splits" / f"{dataset}_{split_name}_{i}"
            dest.mkdir(parents=True, exist_ok=False)
            for role, rows in (("train", train), ("val", val), ("test", held)):
                df.iloc[np.sort(rows)].to_csv(dest / (role + ".csv"), index=False)


def cells(source):
    frame = pd.read_csv(source, dtype={"DepMap_ID": str}).set_index("DepMap_ID", verify_integrity=True)
    if frame.shape[1] != 978:
        raise ValueError("Expected 978 landmark genes")
    n = min(512, len(frame))
    scores = PCA(n_components=n, svd_solver="full").fit_transform(frame.to_numpy(dtype=float))
    np.savez(INPUT/"cells.npz", ids=frame.index.to_numpy(dtype=str),
             expression=np.pad(scores, ((0, 0), (0, 512-n))).astype("float32"))


def drugs(source):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    frame = pd.read_csv(source, dtype={"CID": str}).set_index("CID", verify_integrity=True)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    bits = []
    for smiles in frame.SMILES:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("Invalid SMILES")
        bits.append(generator.GetFingerprintAsNumPy(mol))
    with np.load(source.with_name("vectors.npz"), allow_pickle=False) as vectors:
        keys = vectors["ids"].astype(str)
        lookup = {key: i for i, key in enumerate(keys)}
        if len(lookup) != len(keys):
            raise ValueError("Duplicate CID")
        rows = [lookup[key] for key in frame.index]
        np.savez(INPUT/"drugs.npz", ids=frame.index.to_numpy(dtype=str), morgan=np.stack(bits),
                 gnn=vectors["gnn"][rows], func_pooled=vectors["func_pooled"][rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["drugcombdb", "almanac", "cells", "drugs"])
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    INPUT.mkdir(exist_ok=True)
    if args.step in ("cells", "drugs"):
        {"cells": cells, "drugs": drugs}[args.step](args.source)
    else:
        split(args.step, args.source)
