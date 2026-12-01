# Data (not distributed)

The competition data belongs to the Hi!ckathon 2026 organisers and is **not** included in this repository.
To run the pipeline, place the files below in this folder:

| File | Content |
|---|---|
| `x_train_final.csv`, `x_test_final.csv` | one row per speech: `id`, `date`, `source`, `clean_text` and 214 precomputed features |
| `x_Italia.csv` | Italian Parliament speeches (comparative notebooks only) |
| `comparing_parliaments/*.csv` | one file per parliament (comparative notebooks 03, 04) |

Then convert the large CSVs to parquet once (text stored apart, much faster to load):

```bash
python scripts/to_parquet.py
```

External lexicons (non-commercial licence, downloaded into `data/external/`, never committed):

```bash
python -m hk.nrc download                                  # NRC VAD v2.1 + French table (v1)
python -c "import nltk; nltk.download('vader_lexicon')"    # VADER
```
