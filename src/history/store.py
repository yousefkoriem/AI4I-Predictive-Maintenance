"""SQLite persistence for predictions made through the app."""
import json
import sqlite3
from datetime import datetime

import pandas as pd

from src.config import PROJECT_ROOT, RAW_COLS

DB_PATH = PROJECT_ROOT / "data" / "app" / "history.db"
MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]

# column order in the table: metadata, inputs, outputs
_INPUT_COLS = RAW_COLS
_OUTPUT_COLS = ["Failure Prob", "Alert", "Risk", "Predicted Modes"] + [f"P_{m}" for m in MODES]


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_db() -> None:
    cols = ["id INTEGER PRIMARY KEY AUTOINCREMENT", "timestamp TEXT", "source TEXT"]
    cols += [f'"{c}" TEXT' if c == "Type" else f'"{c}" REAL' for c in _INPUT_COLS]
    cols += [f'"{c}" REAL' if c.startswith(("Failure", "P_")) else f'"{c}" TEXT' for c in _OUTPUT_COLS]
    with _connect() as con:
        con.execute(f"CREATE TABLE IF NOT EXISTS predictions ({', '.join(cols)})")


def log_predictions(inputs: pd.DataFrame, results: pd.DataFrame, source: str) -> None:
    """Append rows. `results` must contain Failure Prob, Alert, Risk, Predicted Modes and one column per mode."""
    init_db()
    out = pd.DataFrame({"timestamp": datetime.now().isoformat(timespec="seconds"), "source": source},
                       index=range(len(inputs)))
    out = pd.concat([out, inputs[_INPUT_COLS].reset_index(drop=True)], axis=1)
    for c in ["Failure Prob", "Alert", "Risk", "Predicted Modes"]:
        out[c] = results[c].values
    for m in MODES:
        out[f"P_{m}"] = results[m].values
    with _connect() as con:
        out.to_sql("predictions", con, if_exists="append", index=False)


def read_history() -> pd.DataFrame:
    init_db()
    with _connect() as con:
        df = pd.read_sql("SELECT * FROM predictions ORDER BY id DESC", con)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def clear_history() -> None:
    init_db()
    with _connect() as con:
        con.execute("DELETE FROM predictions")
