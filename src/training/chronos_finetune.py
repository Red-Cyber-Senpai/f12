"""Chronos fine-tuning on MPS/CPU and C2 ChronosFineTunedForecaster (A2.2)."""

from __future__ import annotations

import json
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml

from src.contracts.forecasting import HORIZON, SCHEMA_VERSION, validate_forecast_frame
from src.forecasting.base import BaseForecaster, MANIFEST_FILENAME, resolve_uri

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "model" / "chronos_ft.yaml"
)


def load_chronos_ft_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load Chronos fine-tuning YAML config."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        return dict(yaml.safe_load(f))


def sample_training_windows(
    panel: pd.DataFrame,
    train_end: date,
    context_length: int = 512,
    prediction_length: int = HORIZON,
    max_windows: int = 256,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Sample (context, target) windows strictly from panel rows with date <= train_end."""
    train_end_ts = pd.Timestamp(train_end)
    work = panel.copy()
    work["_date_ts"] = pd.to_datetime(work["date"])
    train_panel = work[work["_date_ts"] <= train_end_ts].sort_values(
        ["series_id", "_date_ts"]
    )
    if train_panel.empty:
        raise ValueError("No panel rows available at or before train_end.")

    target_col = "sales" if "sales" in train_panel.columns else "unit_sales"
    rng = np.random.default_rng(seed)

    windows: list[tuple[np.ndarray, np.ndarray]] = []
    series_arrays = [
        np.nan_to_num(grp[target_col].to_numpy(dtype=np.float32), nan=0.0)
        for _, grp in train_panel.groupby("series_id", sort=False)
        if len(grp) > prediction_length + 1
    ]
    if not series_arrays:
        raise ValueError("No series long enough for (context, prediction_length) windows.")

    for _ in range(max_windows):
        arr = series_arrays[int(rng.integers(0, len(series_arrays)))]
        max_split = len(arr) - prediction_length
        split_idx = int(rng.integers(1, max_split + 1))
        ctx_start = max(0, split_idx - context_length)
        ctx = arr[ctx_start:split_idx]
        tgt = arr[split_idx : split_idx + prediction_length]
        windows.append((ctx, tgt))

    return windows


def _prepare_chronos_labels(tokenizer: Any, tgt_tensor: Any, scale: Any) -> Any:
    """Pad/slice target to tokenizer.config.prediction_length and mask padded positions to -100."""
    import torch

    tok_pred_len = int(tokenizer.config.prediction_length)
    cur_len = int(tgt_tensor.shape[-1])
    if cur_len < tok_pred_len:
        pad = torch.full(
            (*tgt_tensor.shape[:-1], tok_pred_len - cur_len),
            float("nan"),
            dtype=tgt_tensor.dtype,
            device=tgt_tensor.device,
        )
        tgt_aligned = torch.cat([tgt_tensor, pad], dim=-1)
    elif cur_len > tok_pred_len:
        tgt_aligned = tgt_tensor[..., :tok_pred_len]
    else:
        tgt_aligned = tgt_tensor

    labels, labels_mask = tokenizer.label_input_transform(tgt_aligned, scale)
    return labels.masked_fill(~labels_mask.bool(), -100)


def finetune_chronos(
    panel: pd.DataFrame,
    train_end: date,
    output_uri: str,
    config: dict[str, Any] | None = None,
    resume_from: str | None = None,
) -> dict[str, Any]:
    """Fine-tune Chronos-T5 on MPS/CPU with gradient accumulation and checkpointing."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

    import torch
    from chronos import ChronosPipeline

    cfg = {**load_chronos_ft_config(), **(config or {})}
    model_id = str(cfg.get("model_id", "amazon/chronos-t5-small"))
    context_length = int(cfg.get("context_length", 512))
    prediction_length = int(cfg.get("prediction_length", HORIZON))
    batch_size = int(cfg.get("batch_size", 8))
    grad_accum = int(cfg.get("grad_accum_steps", 4))
    lr = float(cfg.get("learning_rate", 1e-4))
    weight_decay = float(cfg.get("weight_decay", 0.01))
    max_steps = int(cfg.get("max_steps", 200))
    checkpoint_every = int(cfg.get("checkpoint_every", 50))
    seed = int(cfg.get("seed", 42))

    torch.manual_seed(seed)
    device = (
        "mps"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cpu"
    )

    out_dir = resolve_uri(output_uri)
    out_dir.mkdir(parents=True, exist_ok=True)

    load_source = str(resolve_uri(resume_from)) if resume_from is not None else model_id
    token_arg = os.environ.get("HF_TOKEN") or False
    pipeline = ChronosPipeline.from_pretrained(
        load_source,
        device_map=device,
        torch_dtype=torch.float32,
        token=token_arg if resume_from is None else None,
    )

    t5_model = pipeline.model.model
    t5_model.train()
    optimizer = torch.optim.AdamW(
        t5_model.parameters(), lr=lr, weight_decay=weight_decay
    )

    start_step = 0
    if resume_from is not None:
        state_path = resolve_uri(resume_from) / "trainer_state.pt"
        if state_path.exists():
            state = torch.load(state_path, map_location=device)
            start_step = int(state.get("step", 0))
            if "optimizer_state_dict" in state:
                optimizer.load_state_dict(state["optimizer_state_dict"])

    windows = sample_training_windows(
        panel,
        train_end=train_end,
        context_length=context_length,
        prediction_length=prediction_length,
        max_windows=max(batch_size * max_steps * grad_accum, 64),
        seed=seed,
    )

    losses: list[float] = []
    win_idx = 0
    optimizer.zero_grad()

    for step in range(start_step + 1, start_step + max_steps + 1):
        step_loss = 0.0
        for _ in range(grad_accum):
            batch_ctx = []
            batch_tgt = []
            for _ in range(batch_size):
                ctx, tgt = windows[win_idx % len(windows)]
                win_idx += 1
                batch_ctx.append(torch.tensor(ctx, dtype=torch.float32))
                batch_tgt.append(torch.tensor(tgt, dtype=torch.float32))

            ctx_padded = torch.nn.utils.rnn.pad_sequence(
                batch_ctx, batch_first=True, padding_value=float("nan")
            )
            tgt_tensor = torch.stack(batch_tgt, dim=0)

            input_ids, attention_mask, scale = pipeline.tokenizer.context_input_transform(
                ctx_padded
            )
            labels = _prepare_chronos_labels(pipeline.tokenizer, tgt_tensor, scale)

            outputs = t5_model(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
                labels=labels.to(device),
            )
            loss = outputs.loss / grad_accum
            loss.backward()
            step_loss += float(loss.detach().cpu().item())

        torch.nn.utils.clip_grad_norm_(t5_model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        losses.append(step_loss)

        if checkpoint_every > 0 and step % checkpoint_every == 0:
            ckpt_dir = out_dir / f"checkpoint-{step}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            t5_model.save_pretrained(ckpt_dir)
            torch.save(
                {"step": step, "optimizer_state_dict": optimizer.state_dict()},
                ckpt_dir / "trainer_state.pt",
            )
            if device == "mps" and hasattr(torch, "mps"):
                torch.mps.empty_cache()

    t5_model.save_pretrained(out_dir)
    if device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()

    final_step = start_step + max_steps
    selected_base = str(cfg.get("selected_base_model", model_id))
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "model_name": "chronos_ft",
        "version": f"chronos-ft-step{final_step}",
        "class_path": "src.training.chronos_finetune.ChronosFineTunedForecaster",
        "model_id": model_id,
        "selected_base_model": selected_base,
        "train_end": pd.Timestamp(train_end).date().isoformat(),
        "steps": final_step,
        "device": device,
        "config": cfg,
        "metrics": {
            "final_train_loss": losses[-1] if losses else None,
            "mean_train_loss": float(np.mean(losses)) if losses else None,
        },
    }
    (out_dir / MANIFEST_FILENAME).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "meta.json").write_text(
        json.dumps(
            {
                "selected_base_model": selected_base,
                "pipeline_class": "ChronosPipeline",
                "steps": final_step,
                "train_end": manifest["train_end"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return manifest


class ChronosFineTunedForecaster(BaseForecaster):
    """C2 Forecaster wrapper for fine-tuned Chronos-T5 checkpoints."""

    name: str = "chronos_ft"

    def __init__(
        self,
        checkpoint_uri: str | None = None,
        model_id: str = "amazon/chronos-t5-small",
        version: str = "chronos-ft-v1",
        context_length: int = 512,
        batch_size: int = 32,
        num_samples: int = 20,
        device: str = "auto",
    ) -> None:
        self.checkpoint_uri = checkpoint_uri
        self.model_id = model_id
        self.version = version
        self.context_length = context_length
        self.batch_size = batch_size
        self.num_samples = num_samples
        self.device = device
        self._pipeline: Any = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_pipeline"] = None
        return state

    def _ensure_loaded(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline

        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

        import torch
        from chronos import ChronosPipeline

        resolved_device = (
            ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
            if self.device == "auto"
            else self.device
        )
        source = (
            str(resolve_uri(self.checkpoint_uri))
            if self.checkpoint_uri is not None
            else self.model_id
        )
        token_arg = os.environ.get("HF_TOKEN") or False
        self._pipeline = ChronosPipeline.from_pretrained(
            source,
            device_map=resolved_device,
            torch_dtype=torch.float32,
            token=token_arg if self.checkpoint_uri is None else None,
        )
        return self._pipeline

    def fit(self, panel: pd.DataFrame, train_end: date) -> "ChronosFineTunedForecaster":
        return self

    def predict(
        self,
        panel: pd.DataFrame,
        cutoff: date,
        horizon: int = HORIZON,
        series_ids: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        if horizon < 1 or horizon > HORIZON:
            raise ValueError(f"horizon must be within [1, {HORIZON}], got {horizon}")

        import torch

        cutoff_ts = pd.Timestamp(cutoff)
        cutoff_date = cutoff_ts.date()
        history = panel[pd.to_datetime(panel["date"]) <= cutoff_ts].copy()
        if series_ids is not None:
            target_ids = list(series_ids)
            history = history[history["series_id"].isin(target_ids)]
        else:
            target_ids = list(dict.fromkeys(history["series_id"].tolist()))

        if not target_ids:
            raise ValueError("No series available for prediction at or before cutoff.")

        target_col = "sales" if "sales" in history.columns else "unit_sales"
        history = history.sort_values(["series_id", "date"])
        grouped = {
            sid: grp[target_col].tail(self.context_length).to_numpy(dtype=np.float32)
            for sid, grp in history.groupby("series_id", sort=False)
        }

        contexts = [
            torch.tensor(
                np.nan_to_num(grouped[sid], nan=0.0)
                if sid in grouped and len(grouped[sid]) > 0
                else np.zeros(1, dtype=np.float32),
                dtype=torch.float32,
            )
            for sid in target_ids
        ]

        pipeline = self._ensure_loaded()
        target_dates = [cutoff_date + timedelta(days=step) for step in range(1, horizon + 1)]

        rows: list[dict[str, Any]] = []
        for start in range(0, len(contexts), self.batch_size):
            batch_ctx = contexts[start : start + self.batch_size]
            batch_ids = target_ids[start : start + self.batch_size]

            samples = pipeline.predict(
                context=batch_ctx,
                prediction_length=horizon,
                num_samples=self.num_samples,
            )
            samples_np = np.clip(samples.detach().cpu().numpy(), 0.0, None)
            q_np = np.quantile(samples_np, [0.1, 0.5, 0.9], axis=1)  # (3, B, H)
            q_np = np.transpose(q_np, (1, 2, 0))  # (B, H, 3)
            q_np = np.sort(q_np, axis=-1)
            mean_np = np.mean(samples_np, axis=1)

            for idx, sid in enumerate(batch_ids):
                for step_idx in range(horizon):
                    rows.append(
                        {
                            "series_id": sid,
                            "cutoff": cutoff_date,
                            "date": target_dates[step_idx],
                            "horizon_step": step_idx + 1,
                            "model_name": self.name,
                            "model_version": self.version,
                            "q10": float(q_np[idx, step_idx, 0]),
                            "q50": float(q_np[idx, step_idx, 1]),
                            "q90": float(q_np[idx, step_idx, 2]),
                            "mean": float(mean_np[idx, step_idx]),
                        }
                    )

        df = pd.DataFrame(rows)
        validate_forecast_frame(df)
        return df


__all__ = [
    "ChronosFineTunedForecaster",
    "finetune_chronos",
    "load_chronos_ft_config",
    "sample_training_windows",
]


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Fine-tune Chronos on MPS/CPU (A6.3).")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--panel-version", default="v2")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--max-series", type=int, default=None)
    parser.add_argument("--output-uri", default=None)
    args = parser.parse_args()

    cfg = load_chronos_ft_config(args.config)
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps
    out_uri = args.output_uri or str(cfg.get("checkpoint_dir", "f12://models/chronos_ft/"))

    panel_path = resolve_uri(f"f12://processed/panel/{args.panel_version}/panel.parquet")
    if not panel_path.exists() and args.panel_version == "v2":
        panel_path = resolve_uri("f12://processed/panel/v1/panel.parquet")
    panel = pd.read_parquet(panel_path)
    if args.max_series is not None:
        sids = sorted(panel["series_id"].unique().tolist())[: args.max_series]
        panel = panel[panel["series_id"].isin(sids)].copy()

    train_end = date.fromisoformat(str(cfg.get("train_end", "2016-08-15")))
    manifest = finetune_chronos(
        panel=panel,
        train_end=train_end,
        output_uri=out_uri,
        config=cfg,
        resume_from=args.resume,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
