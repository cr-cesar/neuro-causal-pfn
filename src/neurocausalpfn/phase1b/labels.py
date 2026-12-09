"""Clinical labels for the Phase 1b runs, read from a file and never drawn at
random.

The label file is a CSV with an ``id`` column and one column per label
(``nihss``, ``age``, ...). Ids are matched to the image files the same way as
the outcome files of Phase 1 (``data.clinical.parse_lesion_filename``: the
file name without the extension and, for ``lesion{id}_{age}_{sex}`` names,
without the prefix and the last two fields). Empty or ``NA`` cells are
missing values.

The runs train only on the images that have every label they need
(``labelled_ids``) and log that count. A missing file, a missing column, or a
training side with no labelled image raises ``MissingLabelError``. Labels are
standardised with the mean and standard deviation of the training split only
(``Standardiser``), which every checkpoint stores.
"""
import csv
import os
from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

from ..data.clinical import parse_lesion_filename
from ..data.nifti_dataset import MissingLabelError

_MISSING = {"", "NA", "N/A", "NAN", "NONE", "NULL", "."}


def image_id(path: str) -> str:
    return str(parse_lesion_filename(path)["id"]).strip()


def load_label_table(path: str, columns: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """``id -> {column: value}`` for the named columns (case-insensitive
    headers). Missing cells are left out of the inner dict. A file that does
    not exist, has no ``id`` column or lacks a named column raises."""
    if not path:
        raise MissingLabelError(f"this run needs a label file with columns id,{','.join(columns)}; "
                                "none was given")
    if not os.path.isfile(path):
        raise MissingLabelError(f"label file not found: {path}")
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        cols = {c.strip().lower(): c for c in (reader.fieldnames or [])}
        if "id" not in cols:
            raise MissingLabelError(f"{path}: no 'id' column (found {reader.fieldnames})")
        absent = [c for c in columns if c.lower() not in cols]
        if absent:
            raise MissingLabelError(f"{path}: missing label column(s) {absent} (found {reader.fieldnames})")
        table: Dict[str, Dict[str, float]] = {}
        for row in reader:
            key = str(row[cols["id"]]).strip()
            if key in table:
                raise MissingLabelError(f"{path}: id {key} listed twice")
            vals = {}
            for c in columns:
                raw = row.get(cols[c.lower()])
                if raw is None or str(raw).strip().upper() in _MISSING:
                    continue
                try:
                    vals[c] = float(raw)
                except ValueError as e:
                    raise MissingLabelError(f"{path}: id {key}, column {c}: not a number ({raw!r})") from e
            table[key] = vals
    return table


def labelled_ids(ids: Sequence[str], table: Dict[str, Dict[str, float]],
                 columns: Sequence[str]) -> List[int]:
    """Positions of ``ids`` that have every label in ``columns``."""
    return [i for i, k in enumerate(ids) if all(c in table.get(k, {}) for c in columns)]


@dataclass
class Standardiser:
    columns: List[str]
    mean: List[float]
    sd: List[float]

    @classmethod
    def fit(cls, values: np.ndarray, columns: Sequence[str]) -> "Standardiser":
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] < 2:
            raise MissingLabelError("cannot standardise labels from fewer than two training images")
        sd = values.std(axis=0, ddof=1)
        if np.any(sd <= 0):
            raise MissingLabelError(f"a label has no spread on the training side: {dict(zip(columns, sd))}")
        return cls(list(columns), values.mean(axis=0).tolist(), sd.tolist())

    def transform(self, values: np.ndarray) -> np.ndarray:
        return ((np.asarray(values, dtype=np.float64) - np.array(self.mean)) / np.array(self.sd)).astype(np.float32)

    def to_dict(self) -> Dict:
        return {"columns": list(self.columns), "mean": list(self.mean), "sd": list(self.sd)}
