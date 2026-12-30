"""Pack the first 128 ordered records of each drug pair."""
from pathlib import Path
from collections import defaultdict
import json
import torch
from .schemas import CandidatePathBatch, PathRecord


class FastPathBank:
    def __init__(self, path_bank_path=None, max_candidate_paths=128):
        self.max_candidate_paths = max_candidate_paths
        raw_bank = defaultdict(list)
        if path_bank_path is not None:
            with Path(path_bank_path).open(encoding="utf8") as stream:
                for line in stream:
                    row = PathRecord(**json.loads(line))
                    if row.path_type not in range(1, 5):
                        raise ValueError("Invalid mechanism type")
                    raw_bank[self.normalize_pair(row.drug_a_id, row.drug_b_id)].append(row)
            if not raw_bank:
                raise ValueError("The candidate pathway file is empty")
        self._cache = {}
        self._records = {}
        self._path_index = {}
        self._empty_batch = self._build_empty_batch(max_candidate_paths)

        n_total = 0
        for key, paths in raw_bank.items():
            if len(paths) > max_candidate_paths:
                paths = paths[:max_candidate_paths]
            normalized_key = (
                self.normalize_pair(*key) if isinstance(key, tuple) else key
            )
            self._records[normalized_key] = list(paths)
            for record in paths:
                self._path_index[int(record.path_id)] = record
            self._cache[normalized_key] = self._paths_to_batch(
                paths, max_candidate_paths
            )
            n_total += len(paths)


    def _paths_to_batch(self, paths, max_P):
        n = min(len(paths), max_P)
        P = max(n, 1)

        path_type = torch.zeros(1, P, dtype=torch.long)
        target_a_idx = torch.zeros(1, P, dtype=torch.long)
        target_b_idx = torch.zeros(1, P, dtype=torch.long)
        pathway_a_idx = torch.zeros(1, P, dtype=torch.long)
        pathway_b_idx = torch.zeros(1, P, dtype=torch.long)
        mechanism_program_idx = torch.zeros(1, P, dtype=torch.long)
        drug_target_conf = torch.zeros(1, P, 2)
        ppi_distance = torch.zeros(1, P)
        crosstalk_score = torch.zeros(1, P)
        # Activity is disabled.
        pathway_activity = torch.zeros(1, P, 1)
        path_mask = torch.zeros(1, P, dtype=torch.bool)
        path_ids = torch.zeros(1, P, dtype=torch.long)
        has_any_path = torch.tensor([n > 0], dtype=torch.bool)

        for p, path_record in enumerate(paths[:P]):
            path_mask[0, p] = True
            path_type[0, p] = path_record.path_type
            target_a_idx[0, p] = path_record.target_a_idx
            target_b_idx[0, p] = path_record.target_b_idx
            pathway_a_idx[0, p] = path_record.pathway_a_idx
            pathway_b_idx[0, p] = path_record.pathway_b_idx
            mechanism_program_idx[0, p] = path_record.mechanism_program_idx
            drug_target_conf[0, p, 0] = path_record.drug_target_conf_a
            drug_target_conf[0, p, 1] = path_record.drug_target_conf_b
            ppi_distance[0, p] = path_record.ppi_distance or 0.0
            crosstalk_score[0, p] = path_record.pathway_crosstalk_score or 0.0
            path_ids[0, p] = path_record.path_id

        return CandidatePathBatch(
            path_type=path_type,
            target_a_idx=target_a_idx,
            target_b_idx=target_b_idx,
            pathway_a_idx=pathway_a_idx,
            pathway_b_idx=pathway_b_idx,
            mechanism_program_idx=mechanism_program_idx,
            drug_target_conf=drug_target_conf,
            ppi_distance=ppi_distance,
            crosstalk_score=crosstalk_score,
            pathway_activity=pathway_activity,
            path_mask=path_mask,
            path_ids=path_ids,
            has_any_path=has_any_path,
        )

    def _build_empty_batch(self, max_P):
        return self._paths_to_batch([], max_P)

    def normalize_pair(self, drug_a_id, drug_b_id):
        a, b = str(drug_a_id), str(drug_b_id)
        return (min(a, b), max(a, b))

    def get_paths(self, drug_a_id, drug_b_id):
        """Return preserved path records for explanation and provenance."""
        key = self.normalize_pair(drug_a_id, drug_b_id)
        return list(self._records.get(key, []))

    def get_path_record(self, path_id):
        """Resolve a stable path ID to its original path record."""
        return self._path_index.get(int(path_id))


