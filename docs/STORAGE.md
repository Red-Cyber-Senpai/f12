# F12 Central Storage (`$F12_DATA_ROOT`)

Data, model checkpoints, predictions, and explanations are never committed to Git. Both Macs read and write to a shared Windows storage host over Tailscale using `f12://` URIs resolved by `src/common/storage.py`.

## macOS Mount Setup

1. Connect to Tailscale.
2. Mount the SMB share (e.g. `smb://f12-store/project/SelfDemand/f12_store` or via Finder `Cmd+K`).
3. Copy `.env.example` to `.env` and set:
   ```bash
   F12_DATA_ROOT=/Volumes/project/SelfDemand/f12_store
   ```
4. For offline development or CI without the share, set `F12_OFFLINE=1` to map `f12://` URIs to `tests/fixtures/`.

## Directory Layout

```text
$F12_DATA_ROOT/
  raw/favorita/                         # train.csv, items.csv, stores.csv, oil.csv, holidays_events.csv, transactions.csv
  signals/{source}/raw/ , signals/{source}/daily.parquet
  processed/panel/{version}/panel.parquet + panel_meta.json          (C1)
  models/{model_name}/{version}/...  + manifest.json                (C4)
  registry/model_registry.json , registry/decisions.jsonl           (C4, C6)
  predictions/{run_id}/forecasts.parquet , predictions/LATEST.json  (C3)
  explanations/{run_id}/local.parquet , global.json                 (C7)
  monitoring/errors/{as_of}.parquet , monitoring/drift/{as_of}.json (C5, C6)
  experiments/{study}/{run_id}/...
```

## Caching & Atomic Writes

- `resolve("f12://...", cache=True)` caches remote files in `$F12_LOCAL_CACHE` (default `~/.cache/f12`) keyed by `(mtime_ns, size)`.
- `publish(local_path, "f12://...")` and `write_json(obj, "f12://...")` write to a temporary file in the destination directory and atomically rename via `os.replace`.
