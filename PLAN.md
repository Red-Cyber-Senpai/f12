# PLAN.md — F12: Self-Evolving Retail Demand Forecasting with Foundation Models

| | |
|---|---|
| **Goal** | A forecasting system that adapts to changing demand using foundation time-series models (Chronos, TimesFM), multi-source signals, and explainable outputs. |
| **Deliverables** | (1) Foundation forecasting model pipeline · (2) Continual adaptation framework · (3) Multi-source demand signal integration engine · (4) Forecast explainability dashboard |
| **Team** | **Dev A** — M1 Pro, 16 GB — Track A (ML, MPS training, inference) · **Dev B** — Intel Mac, 10 GB — Track B (data, API, UI, eval, tests, integration) |
| **Storage** | Windows desktop over Tailscale, mounted at `$F12_DATA_ROOT`. Data and checkpoints never go into Git. |
| **Deadline** | **TBD — fill in.** Estimates below are in working days (≈ 19 total). |

---

## 1. What the current tree tells us (starting point)

The repo already has most of the module skeletons. The plan is a **consolidation and hardening** build, not a rewrite. Findings that drive Phase 0:

1. **Junk is tracked.** `desktop.ini` in every folder (Google Drive / Windows sync), 13 `App.jsx.*_backup` files, `*.py.*_backup` files in `src/api`, `*.log` files in `reports/` and `monitoring/`, an empty `dashboard/pages/`.
2. **Binary artifacts are in the repo.** `models/**/*.pkl` (including 4 timestamped `lgbm_quantile_adapted_*.pkl`) and `models/registry/*.json`. These move to central storage.
3. **`src/data/` is missing from the tracked tree** but exists locally (compare the two trees). Most likely a `.gitignore` entry `data/` is also hiding `src/data/`. Verify with `git check-ignore -v src/data/aggregate_sales.py`; fix by anchoring to `/data/`.
4. **Three Python versions in use** (`cpython-310`, `-312`, `-313` in `__pycache__`). We standardize on **Python 3.11** (TimesFM has historically had a narrow Python range; confirm against the installed `timesfm` release).
5. **Intel Mac cannot run current PyTorch.** The last macOS x86_64 wheel is torch 2.2.2. Dev B's environment must not need torch at all → requirements split + "serve from artifacts" design (§2).
6. **`App.jsx` is a monolith** (the backup trail shows every feature landed in it). It gets split into pages/components so UI work stays parallel and conflict-free.
7. **Notebooks hold logic.** From now on, logic lives in `src/`; notebooks only call `src/` and narrate.

---

## 2. Target architecture

```
                  ┌──────────── Windows storage ($F12_DATA_ROOT, over Tailscale) ────────────┐
                  │ raw/  signals/  processed/panel/  models/  registry/  predictions/       │
                  │ explanations/  monitoring/  experiments/                                 │
                  └───────▲──────────────────────▲─────────────────────────▲─────────────────┘
                          │ panel.parquet (C1)   │ forecasts/expl. (C3,C7) │ read-only
 Track B ─────────────────┼──────────────────────┼─────────────────────────┼──────────────── Track B
 src/data, src/signals ───┘                      │                         │
   (multi-source panel)                          │                  src/api  ──►  dashboard
                                                 │                  (FastAPI)     (React/Vite)
 Track A ─────────────────────────────────────────┘
 src/forecasting  (Chronos, TimesFM, LGBM-q, residual adapter, ensemble, conformal)
 src/training     (Chronos fine-tune on MPS)
 src/adaptation   (drift detection, champion/challenger, replay)
 src/explainability, src/registry
```

**Key design decision — serve from artifacts.** Foundation models run in batch on Dev A's M1 and publish forecasts and explanations as Parquet files to storage. The API (Dev B, Intel, no torch) reads those artifacts. The only models the API can run live are LightGBM-based (the `lgbm_refit` / `adapter_refit` adaptation strategies), which work on any CPU. This decouples the two machines and the two tracks.

---

## 3. Ground rules

### 3.1 File ownership (zero overlap)

A file has exactly one owner. The other dev may **import** it but never **edit** it. Changes to someone else's file = open an issue for the owner.

| Path | Owner |
|---|---|
| `src/forecasting/**`, `src/training/**` (new), `src/adaptation/**`, `src/explainability/**`, `src/registry/**` (new) | **A** |
| `src/contracts/forecasting.py`, `registry.py`, `adaptation.py`, `explain.py` | **A** |
| `models/**` (until deleted in A0.1), `experiments/**`, `configs/model/**` | **A** |
| `scripts/track_a/**`, `tests/track_a/**`, `requirements-ml.txt`, `docs/MODEL_CARD.md` | **A** |
| Notebooks `02_*`, `03_*`, `05_*` | **A** |
| `src/data/**`, `src/signals/**`, `src/api/**`, `src/db/**`, `src/inventory/**`, `src/evaluation/**` (new), `src/common/**` (new) | **B** |
| `src/contracts/__init__.py`, `panel.py`, `errors.py`, `api.py` | **B** |
| `dashboard/**`, `reports/**`, `monitoring/**`, `configs/signals/**`, `configs/eval/**` | **B** |
| `scripts/track_b/**`, `tests/**` except `tests/track_a/**` | **B** |
| `requirements.txt`, `requirements-base.txt`, `Dockerfile`, `docker-compose.yml`, `Makefile`, `.gitignore`, `.env.example`, `.python-version`, `.github/**`, `README.md`, `HANDOFF.md`, `docs/STORAGE.md` | **B** |
| Notebooks `01_*`, `04_*`, `06_*`–`10_*` | **B** |
| `PLAN.md` | Joint — changed only by a "plan-change" PR approved by both |

Rule of thumb: **the producer of an artifact owns its schema.** B produces the panel and the errors frame; A produces forecasts, registry entries, adaptation decisions, and explanations.

### 3.2 Central storage

- Mount the Windows share on both Macs over Tailscale (e.g. SMB via MagicDNS name `f12-store`) at `/Volumes/f12`. Set `F12_DATA_ROOT=/Volumes/f12`.
- All code addresses storage with URIs like `f12://processed/panel/v1/panel.parquet`, resolved by `src/common/storage.py` (B0.3). Never hard-code paths.
- Reads are cached to `F12_LOCAL_CACHE` (default `~/.cache/f12`) because training over SMB is slow. Writes are atomic (write temp file, then rename).
- `F12_OFFLINE=1` makes code use `tests/fixtures/` so either dev can work without the share.
- Hugging Face model weights stay in the local HF cache on each Mac, not on the share.

Storage layout:

```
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

### 3.3 Environments

| | Dev A (M1 Pro) | Dev B (Intel) |
|---|---|---|
| Python | 3.11 | 3.11 |
| Install | `requirements.txt` (base + ml) | `requirements-base.txt` only |
| Torch | latest arm64, MPS | none (optional CPU torch 2.2.2 only if ever needed) |
| Env | `PYTORCH_ENABLE_MPS_FALLBACK=1`, fp32 on MPS | — |
| Tests | `pytest` (all) | `pytest -m "not ml"` |

`requirements.txt` becomes two lines: `-r requirements-base.txt` and `-r requirements-ml.txt`. Base = fastapi … pytrends, lightgbm, shap, river, scikit-learn, pytest, locust. ML = torch, transformers, accelerate, huggingface-hub, timesfm, chronos-forecasting.

### 3.4 Git workflow

- Branches: `a/<task-id>-slug`, `b/<task-id>-slug`. One task = one PR. Squash merge to `main`.
- Contracts are frozen at tag `contracts-v1` (end of Phase 0). Changing one needs a PR touching only `src/contracts/<file>.py`, a bumped `SCHEMA_VERSION`, and approval from both devs.
- Hard rule enforced in tests: **`import src.forecasting`, `src.adaptation`, `src.registry`, `src.explainability` must not import torch at module load.** Import torch, chronos, and timesfm lazily inside the functions that need them.

---

## 4. Interface contracts

Every contract lives as code in `src/contracts/` with a `SCHEMA_VERSION` constant and a `validate_*` function that raises `ContractError` with a readable message.

### C1 — Panel (B → A) · `src/contracts/panel.py` (B)

One row per `(series_id, date)`, continuous daily, no gaps. Expected ≈ 1,782 series (54 stores × 33 families); the validator checks against the counts in `panel_meta.json`.

| column | dtype | kind | source |
|---|---|---|---|
| `series_id` | string `"{store_nbr}__{family}"` | key | — |
| `date` | date32 | key | — |
| `store_nbr` | int16 | static | stores |
| `family` | string | static | items |
| `store_type`, `city`, `state` | string | static | stores |
| `cluster` | int16 | static | stores |
| `sales` | float32 ≥ 0 | target | train (summed unit_sales, returns clipped to 0) |
| `onpromotion` | int32 | known_future | train |
| `is_holiday_national`, `is_holiday_regional`, `is_holiday_local` | int8 | known_future | holidays |
| `is_workday` | int8 | known_future | holidays (transfers, bridges, work days resolved) |
| `is_payday` | int8 | known_future | calendar (15th and last day of month) |
| `event_flag` | int8 | known_future | holidays type == "Event" (includes 2016 earthquake rows) |
| `oil_price` | float32 | past_observed | oil (forward-filled) |
| `transactions` | float32, nullable | past_observed | transactions |
| `temp_max_c`, `precip_mm` | float32 | past_observed | weather |
| `search_index` | float32 | past_observed | Google Trends, weekly → daily forward-fill |
| `is_closed` | int8 | flag | gap fill (e.g. Dec 25: sales = 0, is_closed = 1) |

```python
SCHEMA_VERSION = 1
KEY_COLS: tuple[str, ...]; STATIC_COLS; KNOWN_FUTURE_COLS; PAST_OBSERVED_COLS; TARGET_COL = "sales"
SIGNAL_SOURCE: dict[str, str]   # column -> one of SIGNAL_SOURCES (shared with C7)
SIGNAL_SOURCES = ("calendar", "promotion", "macro_oil", "store_traffic", "weather",
                  "search_trends", "static", "lag_history", "foundation_model")

# Fixed evaluation calendar (data ends 2017-08-15)
BACKTEST_CUTOFFS = [date(2017,1,31), date(2017,2,28), date(2017,3,28),
                    date(2017,4,25), date(2017,5,23), date(2017,6,20)]
HOLDOUT_CUTOFF = date(2017,7,18)      # holdout 2017-07-19..2017-08-15, touched ONCE in A3.4
REPLAY_START, REPLAY_END = date(2015,7,1), date(2017,7,18)
HORIZON = 28
QUANTILES = (0.1, 0.5, 0.9)

def validate_panel(df: pd.DataFrame) -> None: ...
```

`panel_meta.json`:
```json
{"schema_version": 1, "panel_version": "v1", "created_at": "2026-12-14T10:00:00Z",
 "date_min": "2013-01-01", "date_max": "2017-08-15", "n_series": 1782,
 "columns": {"oil_price": {"dtype": "float32", "kind": "past_observed", "source": "macro_oil"}},
 "signals": {"weather": {"coverage_pct": 97.4, "last_date": "2017-08-15", "lag_days": 0}},
 "sha256": "…"}
```

### C2 — Forecaster protocol (A defines, B calls) · `src/contracts/forecasting.py` (A)

```python
class Forecaster(Protocol):
    name: str          # "seasonal_naive" | "lgbm_quantile" | "chronos_bolt" | "chronos_ft" | "timesfm" | "ensemble"
    version: str
    def fit(self, panel: pd.DataFrame, train_end: date) -> "Forecaster": ...
    def predict(self, panel: pd.DataFrame, cutoff: date, horizon: int = HORIZON,
                series_ids: Sequence[str] | None = None) -> pd.DataFrame: ...   # returns C3 frame
    def save(self, uri: str) -> None: ...
    @classmethod
    def load(cls, uri: str) -> "Forecaster": ...
```

`predict` may only use targets and past_observed columns with `date <= cutoff`, plus known_future columns up to `cutoff + horizon`. The harness enforces this by masking (B1.5), so a model that leaks will see NaNs.

Factory (A, `src/forecasting/factory.py`): `build_forecaster(name: str, **kwargs) -> Forecaster` and `load_forecaster(uri: str) -> Forecaster`, both with lazy imports.

### C3 — Forecast frame + LATEST pointer (A → B) · `src/contracts/forecasting.py` (A)

| column | dtype | notes |
|---|---|---|
| `series_id` | string | |
| `cutoff` | date32 | last observed date |
| `date` | date32 | target date |
| `horizon_step` | int16 | 1..HORIZON |
| `model_name`, `model_version` | string | |
| `q10`, `q50`, `q90` | float32 | `0 <= q10 <= q50 <= q90` |
| `mean` | float32, nullable | |

`validate_forecast_frame(df) -> None`.

`predictions/LATEST.json`:
```json
{"schema_version": 1, "run_id": "20261220T0300-ens", "model_version": "ens-2026.12.20-01",
 "cutoff": "2017-07-18", "horizon": 28, "created_at": "2026-12-20T03:12:00Z",
 "forecasts_uri": "f12://predictions/20261220T0300-ens/forecasts.parquet",
 "explanations_uri": "f12://explanations/20261220T0300-ens/"}
```
`explanations_uri` is `null` until Phase 3.

### C4 — Model registry (A writes, B reads) · `src/contracts/registry.py` (A)

```json
{"schema_version": 1,
 "champion": "ens-2026.12.20-01",
 "models": [{
   "version": "ens-2026.12.20-01",
   "model_type": "ensemble",
   "components": ["chronos_ft-2026.12.18-02", "timesfm-zs-2.0", "lgbm_quantile-2026.12.19-01"],
   "artifact_uri": "f12://models/ensemble/ens-2026.12.20-01/",
   "panel_version": "v1",
   "train_end": "2017-06-20",
   "parent_version": "ens-2026.12.15-01",
   "status": "champion",
   "metrics": {"wql": 0.231, "mase": 0.84, "coverage_80": 0.79, "eval_window": "2017-06-21/2017-07-18"},
   "created_at": "2026-12-20T02:40:00Z",
   "notes": "promoted by drift-triggered cycle"}]}
```
`status` ∈ `champion | challenger | rejected | retired`. Library (A, `src/registry/registry.py`):

```python
def load_registry() -> Registry
def get_champion() -> ModelRecord
def get_model(version: str) -> ModelRecord
def register(record: ModelRecord) -> None            # atomic write
def promote(version: str, reason: str) -> None
def rollback(to_version: str, reason: str) -> None
```
B uses only `load_registry`, `get_champion`, `get_model`.

### C5 — Errors frame (B → A) · `src/contracts/errors.py` (B)

C3 columns + `y` (float32 actual), `wql` (float32, per row, mean pinball over QUANTILES scaled by series mean), `ae` (float32), `covered_80` (bool, `q10 <= y <= q90`). B's `src/evaluation/errors.py` produces it; A's drift detector consumes it.

### C6 — Drift report & adaptation decision (A → B) · `src/contracts/adaptation.py` (A)

```json
// monitoring/drift/{as_of}.json  — DriftReport
{"schema_version": 1, "as_of": "2016-04-24", "model_version": "ens-…",
 "series_drift": [{"series_id": "44__GROCERY I", "detector": "adwin_wql", "detected_on": "2016-04-19", "severity": 0.42}],
 "covariate_drift": [{"column": "transactions", "psi": 0.31}],
 "share_series_drifting": 0.18, "trigger": true, "trigger_reason": "share_series_drifting>0.10"}
```
```json
// one line of registry/decisions.jsonl — AdaptationDecision
{"schema_version": 1, "decision_id": "dec-0042", "as_of": "2016-04-24",
 "trigger": "drift", "strategy": "lgbm_refit",
 "incumbent_version": "…", "candidate_version": "…",
 "incumbent_metrics": {"wql": 0.29, "coverage_80": 0.71},
 "candidate_metrics": {"wql": 0.26, "coverage_80": 0.78},
 "gate": {"min_wql_gain": 0.02, "coverage_band": [0.72, 0.88], "max_family_regression": 0.10},
 "promoted": true, "reason": "wql -10.3%, coverage in band", "dry_run": false,
 "duration_s": 212.4}
```
```python
def detect_drift(errors: pd.DataFrame, panel: pd.DataFrame, as_of: date) -> DriftReport
def run_cycle(panel: pd.DataFrame, as_of: date, strategy: str = "auto",
              dry_run: bool = True) -> AdaptationDecision
# strategy ∈ "auto" | "adapter_refit" | "lgbm_refit" | "chronos_finetune"
# "chronos_finetune" requires torch (Dev A only); the other two run on any CPU.
```

### C7 — Explanations (A → B) · `src/contracts/explain.py` (A)

`explanations/{run_id}/local.parquet` (long format):

| column | dtype | notes |
|---|---|---|
| `series_id`, `cutoff`, `date`, `horizon_step`, `model_version` | — | as C3 |
| `component` | string | `foundation_model` · `adapter` · `lgbm` · `ensemble` |
| `feature` | string | e.g. `onpromotion`, `lag_7`, `context_week_-3` |
| `feature_value` | float32, nullable | |
| `contribution` | float32 | units of sales, on q50 |
| `signal_source` | string | one of `SIGNAL_SOURCES` (C1) |
| `base_value` | float32 | same for all rows of one (series, date) |

Additivity invariant: `base_value + sum(contribution) == q50` within 0.1% relative.

`global.json`:
```json
{"schema_version": 1, "model_version": "…", "method": "tree_shap+fm_decomposition",
 "by_feature": [{"feature": "lag_7", "signal_source": "lag_history", "mean_abs_contribution": 41.2}],
 "by_source": [{"signal_source": "promotion", "share": 0.21}]}
```

### C8 — API responses (B) · `src/contracts/api.py` (B, pydantic v2)

All under `/api/v1`. The API reads C3/C4/C5/C6/C7 artifacts and never imports torch.

| Method & path | Response |
|---|---|
| `GET /health` | `{"status","storage_ok","champion","latest_run_id"}` |
| `GET /series?store_nbr=&family=` | `[{"series_id","store_nbr","family"}]` |
| `GET /forecast/{series_id}?run_id=latest&history_days=90` | `{"series_id","model_version","cutoff","history":[{"date","sales"}],"forecast":[{"date","horizon_step","q10","q50","q90"}]}` |
| `GET /explain/{series_id}?date=` | `{"series_id","date","model_version","base_value","prediction","contributions":[{"feature","feature_value","contribution","signal_source","component"}],"by_source":[{"signal_source","contribution"}]}` |
| `GET /explain/global` | C7 `global.json` |
| `GET /models` | C4 registry |
| `GET /adaptation/events?limit=50` | `[AdaptationDecision]` |
| `POST /adaptation/run` body `{"strategy":"adapter_refit"\|"lgbm_refit","as_of","dry_run":true}` | `{"job_id"}`; `GET /adaptation/jobs/{job_id}` → `{"status","decision": AdaptationDecision\|null}` |
| `GET /monitoring/metrics?days=90` | `[{"date","wql","coverage_80","bias","share_series_drifting"}]` |
| `GET /signals` | `panel_meta.signals` plus freshness flags |
| `GET /metrics/backtest` | leaderboard rows (C9) |

### C9 — Backtest result (B harness, both use) · `src/evaluation/backtest.py` (B)

```python
def run_backtest(forecaster: Forecaster, panel: pd.DataFrame, cutoffs: list[date] = BACKTEST_CUTOFFS,
                 horizon: int = HORIZON, series_ids: list[str] | None = None,
                 refit_each_cutoff: bool = False) -> BacktestResult
@dataclass
class BacktestResult:
    forecasts: pd.DataFrame   # C3
    errors: pd.DataFrame      # C5
    summary: pd.DataFrame     # model_name, model_version, cutoff, wql, mase, coverage_80, bias, n_series
def leaderboard(results: list[BacktestResult]) -> pd.DataFrame   # mean over cutoffs, sorted by wql
```
Metric functions in `src/evaluation/metrics.py`: `wql(y, qdf, quantiles)`, `mase(y, yhat, y_train, m=7)`, `coverage(y, lo, hi)`, `bias(y, yhat)`.

---

## 5. Phases

Each task is sized for one AI-IDE session and one PR. "Done when" is the acceptance test; paste it into the IDE prompt.

### Phase 0 — Repo hygiene, storage, contracts (≈ 2 days)

**Exit criteria**
- `git ls-files | grep -E 'desktop\.ini|_backup|\.pkl$|\.log$'` prints nothing; `src/data/` is tracked.
- Both Macs resolve `f12://raw/favorita/stores.csv` through `src/common/storage.py`.
- All contract files merged, reviewed by both devs, tagged `contracts-v1`.
- On the Intel Mac: `pip install -r requirements-base.txt && pytest -m "not ml"` is green. On the M1: `pytest` is green.

#### Track A

**A0.1 — Move model artifacts to storage**
- Files: `scripts/track_a/migrate_models.py` (new); delete `models/**` from Git.
- Do: upload every file under `models/` to `f12://models/legacy/<same relative path>`, write `manifest.json` (path, sha256, size) next to them, then `git rm -r --cached models/` and delete the folder.
- Depends on: B0.3.
- Done when: `models/` is gone from Git and every legacy file is on storage with a matching sha256.

**A0.2 — ML requirements and MPS smoke check**
- Files: `requirements-ml.txt` (new), `scripts/track_a/check_mps.py` (new).
- Do: list torch, transformers, accelerate, huggingface-hub, timesfm, chronos-forecasting with the version bounds from today's requirements. The script prints torch version and `torch.backends.mps.is_available()`, loads `amazon/chronos-bolt-small`, forecasts 64 random series × 28 steps on MPS, and prints wall time and peak RSS.
- Done when: the script runs on the M1 and finishes in under a minute.

**A0.3 — Track A contract files**
- Files: `src/contracts/forecasting.py`, `registry.py`, `adaptation.py`, `explain.py` (new).
- Do: implement C2, C3, C4, C6, C7 exactly as in §4: dataclasses/Protocols, column constants, `SCHEMA_VERSION`, `validate_*` functions, `to_dict`/`from_dict` for JSON types. Pandas and stdlib only.
- Done when: `tests/track_a/test_contracts_a.py` builds a valid and an invalid example of each and the validators accept/reject them.

**A0.4 — Lazy-import forecasting package and factory**
- Files: `src/forecasting/__init__.py`, `src/forecasting/base.py`, `src/forecasting/factory.py` (new), `tests/track_a/test_import_light.py` (new).
- Do: make `base.py` re-export the C2 Protocol plus a `BaseForecaster` helper (shared save/load via joblib + manifest). `factory.build_forecaster(name, **kw)` maps names to classes with imports inside the function.
- Done when: in a subprocess, `import src.forecasting, src.forecasting.factory` leaves `"torch" not in sys.modules`.

**A0.5 — Registry library**
- Files: `src/registry/__init__.py`, `src/registry/registry.py` (new), `scripts/track_a/convert_legacy_registry.py` (new), `tests/track_a/test_registry.py` (new).
- Do: implement the C4 functions with atomic writes through `src.common.storage.publish`. Convert the legacy `model_registry.json` into the new format (legacy entries get `status: "retired"`).
- Done when: register → promote → rollback round-trips in tests against a temp `F12_DATA_ROOT`, and the champion pointer is always one valid version.

#### Track B

**B0.1 — Repo cleanup and .gitignore**
- Files: `.gitignore`; delete `dashboard/frontend/src/App.jsx.*_backup`, `src/api/routes/*.backup`, `src/api/routes/*_backup`, `src/api/services/*_backup`, all `desktop.ini`, `reports/*.log`, `monitoring/*.log`, `dashboard/pages/`, `arch_tree.txt`.
- Do: `.gitignore` gets `desktop.ini`, `__pycache__/`, `*.pyc`, `*.log`, `/data/` (root-anchored), `*.pkl`, `*.pt`, `*.safetensors`, `.env`, `dashboard/frontend/dist/`, `node_modules/`, `.DS_Store`. Check `git check-ignore -v src/data/aggregate_sales.py` returns nothing and commit `src/data/`.
- Done when: the Phase 0 grep check passes and `src/data/*.py` is tracked. (Leave `models/` alone; that is A0.1.)

**B0.2 — Python version and requirements split**
- Files: `.python-version` (`3.11`), `requirements-base.txt` (new), `requirements.txt`, `Makefile` (new), `pytest.ini` (new, with an `ml` marker).
- Do: move everything except the ML packages into `requirements-base.txt`; `requirements.txt` becomes the two `-r` lines. Makefile targets: `setup-base`, `setup-ml`, `test`, `test-base`, `api`, `ui`, `integration`.
- Done when: a fresh 3.11 venv on the Intel Mac installs `requirements-base.txt` with no torch.

**B0.3 — Storage helper**
- Files: `src/common/__init__.py`, `src/common/storage.py`, `.env.example`, `docs/STORAGE.md` (new), `tests/common/test_storage.py` (new).
- Do:
  ```python
  def data_root() -> Path                         # $F12_DATA_ROOT, clear error if unmounted
  def resolve(uri: str, *, cache: bool = True) -> Path   # f12://… -> local path (copied to cache, keyed by mtime+size)
  def publish(local_path: Path, uri: str) -> str  # atomic copy to storage
  def exists(uri: str) -> bool
  def read_json(uri) -> dict; def write_json(obj, uri) -> str
  ```
  `F12_OFFLINE=1` maps `f12://` to `tests/fixtures/`. `docs/STORAGE.md` explains the Tailscale mount on macOS and the layout in §3.2.
- Done when: tests pass with a temp dir as `F12_DATA_ROOT`, and both Macs resolve a real file.

**B0.4 — Track B contract files**
- Files: `src/contracts/__init__.py`, `panel.py`, `errors.py`, `api.py` (new), `tests/contracts/test_contracts_b.py` (new).
- Do: implement C1, C5, C8 from §4, including the evaluation calendar constants.
- Done when: validators accept a valid example and reject wrong dtypes, gaps, duplicate keys, negative sales, and crossed quantiles.

**B0.5 — Tiny fixtures**
- Files: `scripts/track_b/make_fixtures.py` (new), `tests/fixtures/processed/panel/v1/panel.parquet` and `panel_meta.json`.
- Do: deterministic synthetic panel: 6 series × 2015-01-01..2017-08-15 with weekly seasonality, promo effect, one level shift on 2016-04-16. All C1 columns present.
- Done when: the fixture passes `validate_panel` and is under 2 MB.

**B0.6 — CI**
- Files: `.github/workflows/ci.yml` (new).
- Do: Python 3.11 on ubuntu, install base requirements, `F12_OFFLINE=1 pytest -m "not ml"`.
- Done when: CI is green on `main`.

---

### Phase 1 — Data foundation and baseline forecasters (≈ 5 days)

**Exit criteria**
- `f12://processed/panel/v1/panel.parquet` exists, passes `validate_panel`, and `panel_meta.json` reports coverage for all 5 signal sources.
- Seasonal naive, LightGBM-quantile, Chronos-Bolt zero-shot and TimesFM zero-shot are backtested on all series × 6 cutoffs through B's harness; leaderboard committed at `experiments/p1_leaderboard.csv`.
- A real batch run is published with `LATEST.json`, and the dashboard on the Intel Mac shows a fan chart for any series from it.

#### Track A

**A1.1 — Model feature builder**
- Files: `src/forecasting/features.py` (new), `tests/track_a/test_features.py`.
- Do: `build_direct_features(panel, cutoff, horizon) -> pd.DataFrame` producing one row per (series, horizon_step) with lags relative to cutoff (1, 7, 14, 28, 364 days), rolling means/std (7, 28), known_future covariates at the target date, past_observed values at cutoff, static categoricals. Each feature carries its `signal_source`.
- Done when: on the fixture, a test proves no feature uses a target or past_observed value after cutoff (perturb post-cutoff values → features unchanged).

**A1.2 — LightGBM quantile forecaster**
- Files: `src/forecasting/lgbm_quantile_forecaster.py`.
- Do: conform to C2. One LightGBM model per quantile on `build_direct_features` with `horizon_step` as a feature; sort quantiles to remove crossings; clip at 0.
- Done when: `validate_forecast_frame` passes on fixture output and a backtest runs on the fixture in under 60 s.

**A1.3 — Chronos-Bolt zero-shot forecaster**
- Files: `src/forecasting/chronos_forecaster.py`.
- Do: conform to C2 (`fit` is a no-op). Model `amazon/chronos-bolt-small` (configurable `-base`), device `mps` → fallback `cpu`, context 512, batch size from config; map Bolt's native quantile outputs to q10/q50/q90.
- Done when: all ~1.8k series × 28 steps forecast on the M1 in a measured time recorded in the PR description, and the output validates.

**A1.4 — TimesFM zero-shot forecaster**
- Files: `src/forecasting/timesfm_forecaster.py`.
- Do: conform to C2. TimesFM 2.0 PyTorch checkpoint, horizon 28, context 512; use its quantile head for q10/q90 (Phase 2 calibrates them). Try MPS, fall back to CPU on unsupported ops, and log which was used.
- Done when: same as A1.3.

**A1.5 — Batch forecast CLI**
- Files: `scripts/track_a/run_batch_forecast.py` (new).
- Do: `--model <name|registry version> --cutoff <date> --panel-version v1` → predicts all series, validates, publishes `predictions/{run_id}/forecasts.parquet` and updates `predictions/LATEST.json` (C3).
- Done when: B can read `LATEST.json` and its forecasts from the Intel Mac.

**A1.6 — Phase 1 backtests**
- Files: `scripts/track_a/run_backtests.py` (new), `experiments/p1_leaderboard.csv`.
- Do: run `src.evaluation.backtest.run_backtest` for the 4 models on panel v1; publish full results to `f12://experiments/backtest/p1/`; commit only the leaderboard CSV.
- Depends on: B1.5, B1.4.
- Done when: the leaderboard has 4 rows with wql, mase, coverage_80, bias.

#### Track B

**B1.1 — Item-to-family sales aggregation**
- Files: `src/data/aggregate_sales.py`, `src/data/data_loader.py`, `tests/data/test_aggregate.py`.
- Do: stream `raw/favorita/train.csv` with pyarrow in chunks (peak RAM < 4 GB on the 10 GB Mac), join `items.csv` for family, aggregate to (store_nbr, family, date): sales = sum(unit_sales clipped at 0), onpromotion = count of promoted items (NaN → 0). Log the number of negative rows clipped. Publish `f12://processed/sales_family_daily/v1.parquet`.
- Done when: totals per date match a direct groupby on a 1M-row sample.

**B1.2 — Signal providers: oil, holidays, transactions**
- Files: `src/signals/providers.py`, `tests/signals/test_providers_core.py`.
- Do:
  ```python
  class SignalProvider(Protocol):
      source: str                                   # one of SIGNAL_SOURCES
      kind: Literal["known_future", "past_observed"]
      def fetch(self, start: date, end: date) -> pd.DataFrame     # raw, cached under signals/{source}/raw/
      def to_daily(self, raw: pd.DataFrame) -> pd.DataFrame       # keyed by date [+ store_nbr | city | state | family]
  ```
  Implement `OilProvider` (forward-fill weekends), `HolidayProvider` (national/regional/local matched to store city/state; transferred holidays, Bridge, Work Day handled; `event_flag` for Event rows), `TransactionsProvider`, plus `is_payday`.
- Done when: unit tests cover a transferred holiday, a regional holiday matching only its state's stores, and the oil gap fill.

**B1.3 — Signal providers: weather and search trends**
- Files: `src/signals/providers.py` (same owner, separate PR after B1.2), `configs/signals/search_keywords.yaml` (new), `tests/signals/test_providers_external.py`.
- Do: `WeatherProvider` reads the existing `external_weather_ecuador.parquet` (or refetches from an archive API per store city if configured) → `temp_max_c`, `precip_mm` per city per day. `SearchTrendsProvider` uses pytrends with a family → keyword map, caches responses, retries with backoff, forward-fills weekly to daily, and never refetches if the cache exists.
- Done when: both run offline from cache, and `coverage_pct` is computed per source.

**B1.4 — Panel builder**
- Files: `src/signals/external_signals_pipeline.py`, `tests/signals/test_panel_build.py`.
- Do: `build_panel(version: str) -> str` joins sales + stores + all providers, fills calendar gaps (Dec 25 / Jan 1 → `is_closed=1`, sales 0), casts to C1 dtypes, validates, publishes `panel.parquet` + `panel_meta.json`. CLI: `python -m src.signals.external_signals_pipeline --version v1`.
- Done when: v1 is on storage and passes `validate_panel`.

**B1.5 — Evaluation harness**
- Files: `src/evaluation/__init__.py`, `metrics.py`, `masking.py`, `backtest.py`, `baselines.py`, `cli.py` (new), `tests/evaluation/test_backtest.py`.
- Do: implement C9. `masking.mask_future(panel, cutoff, horizon)` sets target and past_observed columns to NaN after cutoff and drops rows after cutoff + horizon. `baselines.SeasonalNaive` (weekly) conforms to C2 so the harness is testable without Track A. CLI: `python -m src.evaluation.cli --model seasonal_naive --panel-version v1`.
- Done when: SeasonalNaive backtests on the fixture; a deliberately leaky dummy model gets NaN inputs and the test proves it.

**B1.6 — API serving from artifacts**
- Files: `src/api/main.py`, `src/api/routes/forecast.py`, `src/api/routes/system.py`, `src/api/routes/dataset.py`, `src/api/services/forecast_service.py`, `src/api/services/dataset_service.py`; delete `src/api/services/feature_engineering.py`; `tests/api/test_forecast_api.py`.
- Do: implement `/health`, `/series`, `/forecast/{series_id}` per C8. Read `LATEST.json` and forecasts parquet once, cache in memory, reload when `run_id` changes. `F12_FORECAST_BACKEND=mock` serves SeasonalNaive output from the fixture.
- Done when: API tests pass offline, and with storage mounted the API serves A1.5's real run.

**B1.7 — Dashboard split and Forecast Explorer**
- Files: `dashboard/frontend/src/App.jsx`, `src/api/client.js`, `src/pages/ForecastExplorer.jsx`, `src/components/FanChart.jsx`, `src/components/SeriesPicker.jsx` (all under `dashboard/frontend/`).
- Do: `App.jsx` becomes layout + router only, with placeholder routes for Forecast, Explainability, Adaptation, Signals, Models. Forecast Explorer: store/family picker, 90-day history line, q50 line with q10–q90 band, cutoff marker. Use the chart library already in `package.json`; add none.
- Done when: `npm run build` passes and the page renders real data from the local API.

---

### Phase 2 — Self-evolution: fine-tuning, ensemble, adaptation, signal value (≈ 7 days)

**Exit criteria**
- Ensemble + conformal beats the best single model on mean backtest WQL, with `coverage_80` in [0.75, 0.85].
- Replay 2015-07-01 → 2017-07-18: the drift-triggered policy has WQL ≤ static overall and clearly lower in the 8 weeks after the 2016-04-16 earthquake.
- `decisions.jsonl` holds at least one promotion and one rejection with reasons.
- `reports/signal_ablation.csv` shows the WQL impact of each signal source.
- Dashboard Adaptation and Models pages render real decisions and registry data.

#### Track A

**A2.1 — Covariate residual adapter (how foundation models use the signals)**
- Files: `src/forecasting/residual_adapter.py`, `tests/track_a/test_residual_adapter.py`.
- Do: wraps any base Forecaster. Fit LightGBM on `y − base_q50` with `build_direct_features` + `horizon_step` + `base_q50`; adjust all three quantiles by the predicted residual (shift, then clip at 0 and re-sort). Base forecasts for training come from the cached backtest outputs. Report the adapter's gain per signal source by refitting with each source dropped and write it to `experiments/p2_adapter_ablation.csv`.
- Done when: TimesFM+adapter and Chronos+adapter each beat their zero-shot versions on ≥ 4 of 6 cutoffs.

**A2.2 — Chronos fine-tuning on MPS**
- Files: `src/training/__init__.py`, `src/training/chronos_finetune.py`, `configs/model/chronos_ft.yaml` (new).
- Do: fine-tune `amazon/chronos-t5-small` (use Bolt if the installed chronos version supports Bolt fine-tuning) on windows sampled from panel rows ≤ `train_end`: context 512, prediction 28, batch 32 with gradient accumulation, AdamW, fp32, checkpoint every N steps to `f12://models/chronos_ft/{version}/`, resumable, `torch.mps.empty_cache()` between evals. Peak memory target < 10 GB. Wrap the result as `name="chronos_ft"` in the factory.
- Done when: fine-tuned beats zero-shot on ≥ 4 of 6 cutoffs, and training config + metrics land in the model's `manifest.json`.

**A2.3 — Ensemble router**
- Files: `src/forecasting/ensemble_router.py`.
- Do: per-family weights from the last k backtest windows using a softmax over −WQL (temperature in config); quantile-wise weighted average, then sort. Conforms to C2; `save` stores weights and component versions.
- Done when: ensemble beats the best single component on mean backtest WQL.

**A2.4 — Conformal calibration**
- Files: `src/forecasting/conformal_calibrator.py`.
- Do: split-conformal widening/narrowing of q10/q90 per (family, horizon bucket 1–7 / 8–14 / 15–28) fitted on a calibration window just before cutoff; saved as JSON beside the model.
- Done when: calibrated `coverage_80` is in [0.75, 0.85] on the backtest.

**A2.5 — Drift detector**
- Files: `src/adaptation/drift_detector.py`, `tests/track_a/test_drift.py`.
- Do: implement `detect_drift` (C6): per-series ADWIN (river) on daily WQL and Page-Hinkley on bias; PSI on each panel covariate (last 28 days vs previous 180); `trigger` when the share of drifting series > 10% or any covariate PSI > 0.25 (both in config).
- Done when: on the fixture, the 2016-04-16 shift fires a trigger within 7 days and a no-shift control does not.

**A2.6 — Adaptation engine (champion/challenger)**
- Files: `src/adaptation/adaptation_engine.py`, `tests/track_a/test_adaptation_engine.py`.
- Do: implement `run_cycle` (C6). Strategies: `adapter_refit` (cheap), `lgbm_refit` (sliding window + 20% replay sample of older data to avoid forgetting), `chronos_finetune` (A-only, heavy). `auto` picks the cheapest strategy that passes the gate. Gate: WQL gain ≥ 2%, coverage in [0.72, 0.88], no family worse by > 10%, evaluated on the 28 days before `as_of`. Register candidate; promote or reject; append the decision to `decisions.jsonl`. Torch is imported only for `chronos_finetune`.
- Done when: tests cover promote, reject, and rollback; `adapter_refit` and `lgbm_refit` run without torch installed.

**A2.7 — Replay simulator**
- Files: `src/adaptation/replay_simulator.py`, `scripts/track_a/run_replay.py`, `experiments/p2_replay_summary.csv`.
- Do: walk forward weekly from `REPLAY_START` to `REPLAY_END` with policies `static`, `scheduled_28d`, `drift_triggered`, `drift+scheduled`; each step forecasts, scores against actuals, and runs detection/adaptation. Also replay the synthetic scenarios in `demand_drift_simulation.parquet`. Publish per-step results to `f12://experiments/replay/{run_id}/`.
- Done when: the summary CSV compares policies overall and for the post-earthquake window, meeting the Phase 2 exit criterion.

#### Track B

**B2.1 — Errors pipeline and scoring job**
- Files: `src/evaluation/errors.py`, `scripts/track_b/score_latest.py`, `tests/evaluation/test_errors.py`.
- Do: `compute_errors(forecasts: C3, panel: C1) -> C5`. The script scores the LATEST run against available actuals and publishes `monitoring/errors/{as_of}.parquet`.
- Done when: output passes the C5 validator.

**B2.2 — Signal ablation study**
- Files: `src/evaluation/ablation.py`, `scripts/track_b/run_ablation.py`, `reports/signal_ablation.csv`.
- Do: for each signal source, backtest `lgbm_quantile` with that source's columns masked (via the factory), and report ΔWQL vs all signals. Merge A's `experiments/p2_adapter_ablation.csv` into the report as a second section (read-only).
- Done when: the CSV lists every source with ΔWQL and Δcoverage. This is the evidence for deliverable 3.

**B2.3 — Adaptation and model API**
- Files: `src/api/routes/adaptation.py`, `src/api/routes/models.py` (new), `src/api/services/adaptation_service.py`, `tests/api/test_adaptation_api.py`.
- Do: `GET /adaptation/events`, `POST /adaptation/run` (only `adapter_refit` | `lgbm_refit`, `dry_run` default true, FastAPI background task, one job at a time), `GET /adaptation/jobs/{id}`, `GET /models`, all per C8. Calls `src.adaptation.adaptation_engine.run_cycle` and `src.registry` read functions.
- Done when: a dry-run job completes on the Intel Mac and returns a valid AdaptationDecision.

**B2.4 — Monitoring service**
- Files: `src/api/routes/monitoring.py`, `src/api/services/monitoring_service.py`, `tests/api/test_monitoring_api.py`.
- Do: `GET /monitoring/metrics` from the errors files (daily WQL, coverage, bias) joined with `share_series_drifting` from the newest DriftReport per day.
- Done when: response matches C8 for 90 days of replay output.

**B2.5 — Signals endpoint**
- Files: `src/api/routes/signals.py` (new), `src/api/services/dataset_service.py`.
- Do: `GET /signals` from `panel_meta.json`, with a `stale` flag when `last_date` lags the panel `date_max` by more than `lag_days`.
- Done when: the endpoint returns all 5 sources.

**B2.6 — Dashboard: Adaptation and Models pages**
- Files: `dashboard/frontend/src/pages/Adaptation.jsx`, `src/pages/Models.jsx`, `src/components/DriftTimeline.jsx`, `src/components/MetricsChart.jsx`.
- Do: Adaptation page: WQL and coverage over time with drift markers and promotion/rejection markers (tooltip shows decision reason and before/after metrics), plus a "Run dry-run adaptation" button. Models page: registry table with champion badge and lineage via `parent_version`.
- Done when: both pages render real replay output.

**B2.7 — Artifact contract tests**
- Files: `tests/contracts/test_artifacts.py`.
- Do: validate the newest real C3, C4, C6 artifacts on storage against their schemas; skip when `F12_OFFLINE=1`.
- Done when: green against Phase 2 artifacts. Run it at every integration checkpoint.

---

### Phase 3 — Explainability, hardening, final evaluation (≈ 5 days)

**Exit criteria**
- All 5 dashboard pages work on the Intel Mac against real artifacts.
- Explanation additivity test passes for every model type.
- Final holdout (2017-07-19 → 2017-08-15) evaluated **once**; numbers in `experiments/final_holdout.csv` and the final report.
- `docker compose up` works on a clean machine with storage mounted read-only.
- Demo runbook rehearsed end to end.

#### Track A

**A3.1 — Explainability engine**
- Files: `src/explainability/explainability_engine.py`, `tests/track_a/test_explainability.py`.
- Do: `explain_batch(model_version, cutoff, series_ids=None) -> (local_df, global_dict)` per C7.
  - LightGBM: TreeSHAP contributions on the q50 model, grouped by `SIGNAL_SOURCE`.
  - Foundation model + adapter: `base_value` = series mean over the 28 days before cutoff; a `foundation_model` row = FM q50 − base_value; adapter rows = TreeSHAP of the residual model.
  - Ensemble: weight-combine component rows.
- Done when: additivity holds within 0.1% for every (series, date) in tests.

**A3.2 — Foundation-model context saliency**
- Files: `src/explainability/fm_saliency.py` (new).
- Do: occlusion over the context window: replace each of the last 8 weeks with its local mean and record Δq50 as rows with `feature="context_week_-k"`, `signal_source="lag_history"`, `component="foundation_model"` (kept outside the additivity sum and flagged by `component`).
- Done when: on the fixture, the week containing the level shift has the largest saliency.

**A3.3 — Batch explanation publishing**
- Files: `scripts/track_a/run_batch_explain.py` (new), `scripts/track_a/run_batch_forecast.py`.
- Do: after a batch forecast, compute explanations for all series and publish `explanations/{run_id}/local.parquet` + `global.json`; set `explanations_uri` in `LATEST.json`.
- Done when: B's explain endpoints serve them.

**A3.4 — Final holdout evaluation**
- Files: `scripts/track_a/final_eval.py`, `experiments/final_holdout.csv`.
- Do: freeze the champion, forecast from `HOLDOUT_CUTOFF`, score all P1 models + ensemble once. No tuning afterwards.
- Done when: the CSV is committed and the champion is tagged in the registry notes.

**A3.5 — Model card**
- Files: `docs/MODEL_CARD.md`.
- Do: models, data windows, metrics, MPS training settings, known failure modes (closures, sparse families), adaptation gate thresholds.

#### Track B

**B3.1 — Explain API**
- Files: `src/api/routes/explainability.py`, `src/api/services/explainability_service.py`, `tests/api/test_explain_api.py`.
- Do: `GET /explain/{series_id}?date=` and `GET /explain/global` per C8, reading C7 artifacts with an LRU cache.
- Done when: responses validate and p95 latency < 200 ms locally.

**B3.2 — Dashboard: Explainability page**
- Files: `dashboard/frontend/src/pages/Explainability.jsx`, `src/components/Waterfall.jsx`, `src/components/SourceBreakdown.jsx`, `src/components/SaliencyStrip.jsx`.
- Do: click a forecast date → waterfall from `base_value` to q50; bar chart of contribution by signal source; global importance; context-week saliency strip; model version shown.
- Done when: renders for any series from the real run.

**B3.3 — Dashboard: Signals page**
- Files: `dashboard/frontend/src/pages/Signals.jsx`.
- Do: per-source coverage, last date, stale flag, and the ablation ΔWQL from `reports/signal_ablation.csv` (served via `GET /metrics/backtest` or a small static JSON copied at build time).
- Done when: all 5 sources shown.

**B3.4 — End-to-end and load tests**
- Files: `tests/e2e/test_demo_flow.py`, `tests/load/locustfile.py`, `reports/api_performance_results.csv`.
- Do: e2e on fixtures: health → series → forecast → explain → adaptation dry run → events. Locust against forecast and explain endpoints.
- Done when: e2e green offline; p95 < 200 ms at 50 users locally.

**B3.5 — Docker**
- Files: `Dockerfile`, `dashboard/frontend/Dockerfile`, `dashboard/frontend/nginx.conf`, `docker-compose.yml`.
- Do: API image from `requirements-base.txt` only; storage mounted read-only at `/data` with `F12_DATA_ROOT=/data`; nginx serves the built UI and proxies `/api`.
- Done when: `docker compose up` serves the dashboard against real artifacts.

**B3.6 — Docs and demo runbook**
- Files: `README.md`, `HANDOFF.md`, `reports/F12_Comprehensive_Project_Report.md`, `scripts/track_b/demo.sh`.
- Do: quickstart for both machines; demo order: Forecast Explorer → Explainability → Signals → Adaptation (show earthquake replay + one live dry run) → Models. Report pulls the P1 leaderboard, P2 replay and ablation, and final holdout numbers.
- Done when: a teammate follows README from a clean clone and reaches a working dashboard.

---

## 6. Integration checkpoints

At the end of every phase, on Dev B's Intel Mac with storage mounted:

1. `git pull && make setup-base && make test-base`
2. `pytest tests/contracts/test_artifacts.py` against the newest real artifacts
3. `make api` + `make ui`, then click through every page built so far
4. Record the outcome in `HANDOFF.md`; nothing moves to the next phase until the exit criteria above are met.

Hand-off order inside a phase (so nobody waits): A publishes artifacts → B points the API at them → B2.7 contract test → demo.

---

## 7. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Intel Mac can't install torch > 2.2.2 | B never needs torch: base requirements, serve-from-artifacts, lazy imports enforced by test |
| TimesFM Python/torch constraints | Pin Python 3.11; A0.2 smoke check before any TimesFM work; Chronos path can carry the project alone |
| MPS unsupported ops / memory | `PYTORCH_ENABLE_MPS_FALLBACK=1`, fp32, small models (≤ ~50M params for fine-tuning), CPU fallback logged |
| SMB over Tailscale is slow or drops | Local read cache, atomic writes, `F12_OFFLINE=1` fixture mode |
| 10 GB RAM vs ~125M-row `train.csv` | Chunked pyarrow streaming in B1.1; aggregation runs once and the output is cached |
| Google Trends rate limits | Cache everything; trends is one of five sources, so ablation still works if it's thin |
| Leakage in backtests | Masking in the harness (B1.5), leakage tests in A1.1, holdout touched once (A3.4) |
| Concurrent registry writes | Single writer (`src/registry`), atomic rename, API runs one adaptation job at a time |
| Contract drift | Frozen `contracts-v1`, artifact contract tests at every checkpoint |

---

## 8. Template for handing a task to an AI coding IDE

```
Task <ID> from PLAN.md: <title>
Only create/modify these files: <Files list>. Do not touch any other file.
Read these contracts first: <src/contracts/...> (do not edit them).
Requirements: <the "Do" bullet, verbatim>
Acceptance: <the "Done when" bullet, verbatim>. Add or update tests to prove it.
Constraints: Python 3.11; no torch import at module level outside src/training and
model wrapper internals; storage only via src/common/storage.py (f12:// URIs).
```
