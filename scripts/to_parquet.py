"""Convert the large CSVs to parquet once (numeric features + id/date/source; text stored separately).

Run: python scripts/to_parquet.py
"""
import pyarrow.csv as pv, pyarrow.parquet as pq, pyarrow as pa
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "data"
(D / "parquet").mkdir(exist_ok=True)
for name in ["x_train_final", "x_test_final", "x_Italia"]:
    out = D / "parquet" / f"{name}.parquet"
    if out.exists():
        continue
    t = pv.read_csv(D / f"{name}.csv", convert_options=pv.ConvertOptions(column_types={"date": pa.string()}))
    pq.write_table(t.drop(["clean_text"]), out)
    pq.write_table(t.select([c for c in ("id", "clean_text") if c in t.column_names]), D / "parquet" / f"{name}_text.parquet")
    print(name, t.num_rows, t.num_columns, flush=True)
