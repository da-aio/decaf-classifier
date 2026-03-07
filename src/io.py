"""
Excel I/O utilities.

load_excel  – load a single .xlsx file into a DataFrame.
save_excel  – write a dict of {sheet_name: DataFrame} to a single .xlsx file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd


def load_excel(path: str | Path) -> pd.DataFrame:
    """Load an Excel file and return a DataFrame.

    Raises FileNotFoundError if the file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Excel file not found: {path}")
    return pd.read_excel(path, engine="openpyxl")


def save_excel(sheets: Dict[str, pd.DataFrame], path: str | Path) -> None:
    """Write multiple DataFrames as named sheets in a single .xlsx file.

    Parent directories are created automatically.

    Args:
        sheets: mapping of sheet_name -> DataFrame (order preserved in Python 3.7+).
        path:   output file path; must end with .xlsx.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)
