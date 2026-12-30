"""Unattended, resumable three-position GatedMLP experiments for Kaggle.

The runner reuses the official COOLANT training functions supplied by the
companion notebook. Every run owns its model, optimizer, scheduler, checkpoints,
figures and metrics. Completed runs are skipped after a session restart.
"""

from __future__ import annotations

import gc
import json
import os
import random
import shutil
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .coolant_official import COOLANT_Official
from .gated_mlp_ablation import configure_gate_ablation


ABLATION_GATES = {
    "all_on": {"cl_projection": True, "post_cmf": True, "final_classifier": True},
    "no_cl_projection": {"cl_projection": False, "post_cmf": True, "final_classifier": True},
    "no_post_cmf": {"cl_projection": True, "post_cmf": False, "final_classifier": True},
    "no_final_classifier": {"cl_projection": True, "post_cmf": True, "final_classifier": False},
    "only_cl_projection": {"cl_projection": True, "post_cmf": False, "final_classifier": False},
    "only_post_cmf": {"cl_projection": False, "post_cmf": True, "final_classifier": False},
    "only_final_classifier": {"cl_projection": False, "post_cmf": False, "final_classifier": True},
    "all_off": {"cl_projection": False, "post_cmf": False, "final_classifier": False},
    # LayerNorm isolation (mục 8): whole-model variants
    "swiglu_no_layernorm": {"cl_projection": "gated_no_ln", "post_cmf": "gated_no_ln", "final_classifier": "gated_no_ln"},
    "mlp_layernorm": {"cl_projection": "mlp_ln", "post_cmf": "mlp_ln", "final_classifier": "mlp_ln"},
}


def _json_dump(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, default=str))


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _capture_rng() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


class KaggleRunUploader:
    """Version one private Kaggle dataset per run, without deleting other runs."""

    def __init__(self, enabled: bool, username: str | None = None):
        self.enabled = enabled
        self.api = None
        self.username = username or os.environ.get("KAGGLE_USERNAME")
        if not enabled:
            return
        from kaggle.api.kaggle_api_extended import KaggleApi

        self.api = KaggleApi()
        self.api.authenticate()
        self.username = self.api.get_config_value("username") or self.username

    def upload(self, run_dir: Path, slug: str) -> str | None:
        if self.api is None or not self.username:
            return None
        staging = run_dir.parent / f".upload_{run_dir.name}"
        if staging.exists():
            shutil.rmtree(staging)
        shutil.copytree(run_dir, staging, ignore=shutil.ignore_patterns("latest.pth"))
        (staging / "dataset-metadata.json").write_text(
            json.dumps(
                {
                    "title": f"COOLANT gate ablation {run_dir.name}",
                    "id": f"{self.username}/{slug}",
                    "licenses": [{"name": "other"}],
                }
            )
        )
        try:
            try:
                self.api.dataset_create_version(
                    str(staging),
                    f"Update {run_dir.name} {datetime.now().isoformat(timespec='seconds')}",
                    delete_not_versioned_files=True,
                )
            except Exception:
                self.api.dataset_create_new(str(staging))
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        return f"https://www.kaggle.com/datasets/{self.username}/{slug}"


def _build_training_components(model, device, config):
    loss_ce = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    loss_kl = torch.nn.KLDivLoss(reduction="batchmean")

    def make_optim(params):
        return torch.optim.AdamW(
            params,
            lr=config["training"]["lr"],
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=config["training"]["weight_decay"],
        )

    optimizers = {
        "similarity": make_optim(model.similarity_module.parameters()),
        "detection": make_optim(model.detection_module.parameters()),
    }
    if model.use_itc:
        optimizers["itc"] = make_optim(model.clip_module.parameters())

    warmup = config["training"]["warmup_epochs"]
    total = config["training"]["max_epochs"]

    def lr_factor(epoch):
        if epoch < warmup:
            return epoch / max(1, warmup)
        progress = (epoch - warmup) / max(1, total - warmup)
        return max(0.0, 0.5 * (1 + np.cos(np.pi * progress)))

    schedulers = {
        key: torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
        for key, opt in optimizers.items()
    }
    return {"ce": loss_ce, "kl": loss_kl}, optimizers, schedulers


def _save_training_checkpoint(path, model, optimizers, schedulers, state, config, gate_audit):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_states": {key: opt.state_dict() for key, opt in optimizers.items()},
            "scheduler_states": {key: sch.state_dict() for key, sch in schedulers.items()},
            "rng_state": _capture_rng(),
            "config": config,
            "gate_ablation": gate_audit,
            **state,
        },
        path,
    )


def _load_training_checkpoint(path, model, optimizers, schedulers, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    for key, opt in optimizers.items():
        opt.load_state_dict(ckpt["optimizer_states"][key])
    for key, sch in schedulers.items():
        sch.load_state_dict(ckpt["scheduler_states"][key])
    _restore_rng(ckpt["rng_state"])
    return ckpt


def _save_plots(run_dir: Path, history: list[dict], name: str, cm: np.ndarray | None = None) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    df = pd.DataFrame(history)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(f"COOLANT gate ablation: {name}")
    axes[0, 0].plot(df.epoch, df.train_loss_itm, label="L_ITM")
    axes[0, 0].plot(df.epoch, df.train_loss_itc, label="L_ITC")
    axes[0, 0].plot(df.epoch, df.train_loss_sem, label="L_SEM")
    axes[0, 0].set_title("Task 1 losses")
    axes[0, 1].plot(df.epoch, df.train_loss_det, label="Train")
    axes[0, 1].plot(df.epoch, df.val_loss, label="Dev")
    axes[0, 1].set_title("Detection loss")
    axes[1, 0].plot(df.epoch, df.train_macro_f1, label="Train")
    axes[1, 0].plot(df.epoch, df.val_macro_f1, label="Dev")
    axes[1, 0].plot(df.epoch, df.ema_val_macro_f1, label="Dev EMA")
    axes[1, 0].set_title("Macro F1")
    axes[1, 1].plot(df.epoch, df.val_real_f1, label="Real F1")
    axes[1, 1].plot(df.epoch, df.val_fake_f1, label="Fake F1")
    axes[1, 1].set_title("Dev per-class F1")
    for ax in axes.flat:
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "training_curves.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    if cm is not None:
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Real", "Fake"], yticklabels=["Real", "Fake"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Test confusion matrix: {name}")
        fig.tight_layout()
        fig.savefig(run_dir / "test_confusion_matrix.png", dpi=140, bbox_inches="tight")
        plt.close(fig)


def _test_predictions(model, loaders, device, helpers):
    labels, predictions, probabilities = [], [], []
    model.eval()
    with torch.no_grad():
        for caption, image, _ in loaders["test"]:
            caption, image = caption.to(device), image.to(device)
            dc, di, dl = helpers["make_detection_batch"](caption, image, shift=3)
            dc, di, dl = dc.to(device), di.to(device), dl.to(device)
            output = model(dc, di)
            labels.extend(dl.cpu().numpy())
            predictions.extend(output["detection_logits"].argmax(1).cpu().numpy())
            probabilities.extend(F.softmax(output["detection_logits"], dim=1)[:, 1].cpu().numpy())
    return labels, predictions, probabilities


def run_one_ablation(name, config, loaders, device, helpers, uploader=None):
    """Run one variant; resume from latest.pth when present."""
    if name not in ABLATION_GATES:
        raise ValueError(f"Unknown ablation: {name}")
    seed = config["training"]["seed"]
    run_dir = Path(config["paths"]["output_root"]) / name / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.json"
    if status_path.exists():
        status = json.loads(status_path.read_text())
        if status.get("status") == "completed" and (run_dir / "test_metrics.json").exists():
            print(f"SKIP completed: {name} → {run_dir}", flush=True)
            return json.loads((run_dir / "test_metrics.json").read_text())

    _json_dump(status_path, {"status": "running", "ablation": name, "seed": seed,
                             "started_at": datetime.now().isoformat()})
    _seed_everything(seed)
    model_cfg = dict(config["model"])
    model = COOLANT_Official(model_cfg).to(device)
    gate_audit = configure_gate_ablation(model, gates=ABLATION_GATES[name])
    losses, optimizers, schedulers = _build_training_components(model, device, config)
    _json_dump(run_dir / "config.json", config)
    _json_dump(run_dir / "gate_inventory.json", gate_audit)

    latest_path = run_dir / "latest.pth"
    if latest_path.exists():
        ckpt = _load_training_checkpoint(latest_path, model, optimizers, schedulers, device)
        start_epoch = ckpt["epoch"] + 1
        history = ckpt["history"]
        best_val_f1 = ckpt["best_val_f1"]
        best_val_acc = ckpt["best_val_acc"]
        ema_val_f1 = ckpt["ema_val_f1"]
        epochs_no_improve = ckpt["epochs_no_improve"]
        print(f"RESUME {name} from epoch {start_epoch}", flush=True)
    else:
        start_epoch = 0
        history = []
        best_val_f1 = best_val_acc = -1.0
        ema_val_f1 = None
        epochs_no_improve = 0

    best_path = run_dir / "best_macro_f1.pth"
    acc_path = run_dir / "best_accuracy.pth"
    training_cfg = config["training"]
    warmup = training_cfg["detection_warmup_epochs"]
    ema_decay = training_cfg["val_ema_decay"]
    patience = training_cfg["early_stopping_patience"]
    for epoch in range(start_epoch, training_cfg["max_epochs"]):
        train_detection = epoch >= warmup
        tr = helpers["train_one_epoch"](
            epoch, model, loaders, optimizers, losses, device, config,
            train_detection=train_detection,
        )
        va = helpers["evaluate"](model, loaders["dev"], device, "val", losses)
        for scheduler in schedulers.values():
            scheduler.step()
        rec = {
            "epoch": epoch,
            "train_detection": train_detection,
            **tr,
            **{key: val for key, val in va.items() if key != "confusion_matrix"},
            "ema_val_macro_f1": None,
        }
        if train_detection:
            ema_val_f1 = va["val_macro_f1"] if ema_val_f1 is None else (
                ema_decay * ema_val_f1 + (1 - ema_decay) * va["val_macro_f1"]
            )
            rec["ema_val_macro_f1"] = ema_val_f1
            if ema_val_f1 > best_val_f1:
                best_val_f1 = ema_val_f1
                epochs_no_improve = 0
                _save_training_checkpoint(
                    best_path, model, optimizers, schedulers,
                    {"epoch": epoch, "history": history, "best_val_f1": best_val_f1,
                     "best_val_acc": best_val_acc, "ema_val_f1": ema_val_f1,
                     "epochs_no_improve": epochs_no_improve}, config, gate_audit,
                )
            else:
                epochs_no_improve += 1
            if va["val_accuracy"] > best_val_acc:
                best_val_acc = va["val_accuracy"]
                _save_training_checkpoint(
                    acc_path, model, optimizers, schedulers,
                    {"epoch": epoch, "history": history, "best_val_f1": best_val_f1,
                     "best_val_acc": best_val_acc, "ema_val_f1": ema_val_f1,
                     "epochs_no_improve": epochs_no_improve}, config, gate_audit,
                )
        history.append(rec)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        state = {"epoch": epoch, "history": history, "best_val_f1": best_val_f1,
                 "best_val_acc": best_val_acc, "ema_val_f1": ema_val_f1,
                 "epochs_no_improve": epochs_no_improve}
        _save_training_checkpoint(latest_path, model, optimizers, schedulers, state, config, gate_audit)
        _save_plots(run_dir, history, name)
        print(f"{name} | ep={epoch} val_f1={va['val_macro_f1']:.4f} ema={ema_val_f1}", flush=True)
        if train_detection and epochs_no_improve >= patience:
            break

    if not best_path.exists():
        raise RuntimeError(f"No best checkpoint for {name}: detection warmup never completed")
    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    labels, predictions, probabilities = _test_predictions(model, loaders, device, helpers)
    test_eval = helpers["evaluate"](model, loaders["test"], device, "test", losses)
    metrics = helpers["compute_metrics"](labels, predictions, "test")
    metrics["test_loss"] = test_eval["test_loss"]
    metrics["best_epoch"] = best["epoch"]
    metrics["ablation"] = name
    metrics["seed"] = seed
    _json_dump(run_dir / "test_metrics.json", metrics)
    pd.DataFrame({
        "sample_index": np.arange(len(labels)),
        "true_label": labels,
        "predicted_label": predictions,
        "fake_probability": probabilities,
    }).to_csv(run_dir / "predictions.csv", index=False)
    cm = helpers["confusion_matrix"](labels, predictions, labels=[0, 1])
    _save_plots(run_dir, history, name, cm)
    latest_path.unlink(missing_ok=True)
    _json_dump(status_path, {
        "status": "completed", "ablation": name, "seed": seed,
        "best_epoch": best["epoch"], "test_macro_f1": metrics["test_macro_f1"],
        "completed_at": datetime.now().isoformat(),
    })
    if uploader:
        tag = config.get("experiment_tag", "")
        url = uploader.upload(run_dir, f"coolant-gate{tag}-{name}-seed-{seed}")
        _json_dump(run_dir / "upload.json", {"url": url, "uploaded_at": datetime.now().isoformat()})
        print(f"UPLOADED {name}: {url}", flush=True)
    del model, optimizers, schedulers
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics


def run_all_ablations(config, loaders, device, helpers, selected=None, uploader=None):
    """Run selected variants sequentially; continue after per-run failures."""
    names = selected or list(ABLATION_GATES)
    unknown = set(names) - set(ABLATION_GATES)
    if unknown:
        raise ValueError(f"Unknown variants: {sorted(unknown)}")
    results = []
    for name in names:
        try:
            metrics = run_one_ablation(name, config, loaders, device, helpers, uploader)
            results.append(metrics)
        except Exception as exc:
            run_dir = Path(config["paths"]["output_root"]) / name / f"seed_{config['training']['seed']}"
            run_dir.mkdir(parents=True, exist_ok=True)
            _json_dump(run_dir / "status.json", {
                "status": "failed", "ablation": name,
                "error": str(exc), "traceback": traceback.format_exc(),
            })
            print(f"FAILED {name}: {exc}\n{traceback.format_exc()}", flush=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        finally:
            rows = []
            for status_path in Path(config["paths"]["output_root"]).glob("*/seed_*/status.json"):
                status = json.loads(status_path.read_text())
                metrics_path = status_path.parent / "test_metrics.json"
                if status.get("status") == "completed" and metrics_path.exists():
                    rows.append(json.loads(metrics_path.read_text()))
            if rows:
                pd.DataFrame(rows).to_csv(Path(config["paths"]["output_root"]) / "summary.csv", index=False)
    return pd.DataFrame(results)
