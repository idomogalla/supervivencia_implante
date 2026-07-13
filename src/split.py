import os
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

COMMON_TEST_SIZE = 0.20
COMMON_RANDOM_STATE = 32
HOLDOUT_IDS_FILENAME = "holdout_ids.csv"

def ensure_failure_target(
    df: pd.DataFrame,
    *,
    survival_col: str,
    failure_col: str,
) -> pd.DataFrame:
    df = df.copy()
    if failure_col not in df.columns:
        df[failure_col] = 1 - df[survival_col]
    return df

def split_train_dev_holdout(
    df: pd.DataFrame,
    *,
    id_col: str,
    stratify_col: str,
    output_dir: str | os.PathLike[str],
    test_size: float = COMMON_TEST_SIZE,
    random_state: int = COMMON_RANDOM_STATE,
    reuse_existing: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    if id_col not in df.columns:
        raise ValueError(f"No existe la columna de ID: {id_col}")
    if stratify_col not in df.columns:
        raise ValueError(f"No existe la columna para estratificar: {stratify_col}")
    if df[id_col].duplicated().any():
        raise ValueError(f"La columna {id_col} contiene IDs duplicados.")

    output_path = Path(output_dir) / HOLDOUT_IDS_FILENAME
    output_path.parent.mkdir(parents=True, exist_ok=True)
    expected_holdout_n = int(round(len(df) * test_size))

    if reuse_existing and output_path.exists():
        holdout_ids_df = pd.read_csv(output_path)
        if id_col not in holdout_ids_df.columns:
            raise ValueError(f"{output_path} no contiene la columna {id_col}.")
        holdout_ids = set(holdout_ids_df[id_col])
        missing_ids = holdout_ids.difference(set(df[id_col]))
        if missing_ids:
            raise ValueError(
                f"{output_path} contiene {len(missing_ids)} IDs que no existen en el dataset actual."
            )
        if len(holdout_ids) != expected_holdout_n:
            raise ValueError(
                f"{output_path} contiene {len(holdout_ids)} IDs; se esperaban {expected_holdout_n} "
                f"para test_size={test_size} y n={len(df)}."
            )
        is_holdout = df[id_col].isin(holdout_ids)
    else:
        _, holdout = train_test_split(
            df,
            test_size=test_size,
            random_state=random_state,
            stratify=df[stratify_col],
        )
        holdout_ids = set(holdout[id_col])
        is_holdout = df[id_col].isin(holdout_ids)
        _write_holdout_ids(
            df.loc[is_holdout],
            output_path=output_path,
            id_col=id_col,
            stratify_col=stratify_col,
            test_size=test_size,
            random_state=random_state,
        )

    train_dev = df.loc[~is_holdout].copy()
    holdout = df.loc[is_holdout].copy()

    if len(holdout) != expected_holdout_n:
        raise ValueError(f"El holdout tiene {len(holdout)} filas; se esperaban {expected_holdout_n}.")

    return train_dev, holdout, output_path

def _write_holdout_ids(
    holdout: pd.DataFrame,
    *,
    output_path: Path,
    id_col: str,
    stratify_col: str,
    test_size: float,
    random_state: int,
) -> None:
    columns: dict[str, Any] = {
        id_col: holdout[id_col].to_numpy(),
        stratify_col: holdout[stratify_col].to_numpy(),
        "split": "holdout",
        "test_size": test_size,
        "random_state": random_state,
    }
    pd.DataFrame(columns).sort_values(id_col).to_csv(output_path, index=False)