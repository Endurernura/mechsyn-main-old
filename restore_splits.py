"""Restore study partitions from local response tables and the MechSyn data download."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
LABELS = {"almanac": "Score", "drugcombdb": "Bliss"}
IDS = ["Drug1_CID", "Drug2_CID", "DepMap_ID"]
ROLES = ("train", "val", "test")


def read_table(path, db):
    columns = IDS + [LABELS[db]]
    table = pd.read_csv(path, dtype=str, usecols=columns)[columns]
    if table.isna().any().any():
        raise ValueError("Missing response or identifier")
    for field in IDS[:2]:
        table[field] = "CIDs" + table[field].str.replace(r"^CIDs", "", regex=True).str.zfill(8)
        if not table[field].str.fullmatch(r"CIDs[0-9]{8}").all():
            raise ValueError("Expected numeric PubChem CIDs or CIDs followed by eight digits")
    table[columns[-1]] = table[columns[-1]].astype(float)
    if not np.isfinite(table[columns[-1]]).all():
        raise ValueError("Nonfinite response")
    return table


def restore(bundle, db, source, dest):
    folder = bundle / "split" / db
    table = read_table(source, db)
    table = table.sort_values(list(table.columns), kind="stable").reset_index(drop=True)
    tasks = [f"{db}_{s}_{i}" for s in ("STD", "SC") for i in range(5)]
    if any((dest / task).exists() for task in tasks):
        raise FileExistsError("Existing partition directory. Use a fresh output location.")
    with np.load(folder / "indices.npz", allow_pickle=False) as archive:
        for task in tasks:
            nums = [archive[task+"_"+role] for role in ROLES]
            if not np.array_equal(np.sort(np.concatenate(nums)), np.arange(len(table))):
                raise ValueError("Invalid partition indices")
            if "_SC_" in task:
                cells = table.DepMap_ID.to_numpy()
                if set(cells[nums[2]]) & set(cells[np.concatenate(nums[:2])]):
                    raise ValueError("Held-out cells overlap training or validation cells")
        for task in tasks:
            directory = dest / task
            directory.mkdir(parents=True)
            for role in ROLES:
                table.iloc[archive[task+"_"+role]].to_csv(directory / (role+".csv"), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=LABELS)
    parser.add_argument("--bundle", type=Path, default=ROOT/"MechSyn_data")
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    default = args.bundle/"processed/almanac.csv" if args.dataset=="almanac" else ROOT/"raw/drugcombdb.csv"
    restore(args.bundle, args.dataset, args.source or default, ROOT/"inputs/splits")
