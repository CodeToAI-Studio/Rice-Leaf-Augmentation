"""Train and evaluate one condition (spec v1.0 §4-§10).

  python -I src/train.py --block main --model mnv3 --dataset kaggle --arm basic --fraction 0.10 --seed 42
  python -I src/train.py --pilot --model mnv3 --dataset kaggle --arm mixed --fraction 0.10 --seed 7
  python -I src/train.py --smoke ...   (1 + 1 epochs, pilot data, for code checks only)

Pilot and smoke runs use the seed-7 pilot splits and never touch test, external or
corruption data.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import platform
import random
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import metrics as M  # noqa: E402
import models  # noqa: E402
from data.cache import Cache, read_csv  # noqa: E402
from data.pipelines import (ARMS, CachedImages, MEAN, STD, batch_mixer,  # noqa: E402
                            eval_transform, resize224, train_transform)

SPLITS = ROOT / "data" / "splits"
PRIMARY_CLASSES = ["BLB", "BS", "H", "LB", "LS", "NBS"]
# dataset key -> (split folder, cache name, evaluate on external set?)
DATA = {
    "kaggle": ("kaggle", "kaggle", True),
    "kaggle_leaky": ("kaggle_leaky_d14", "kaggle", True),
    "munna": ("riceleafdiseasebd", "munna", False),
}
FRACTIONS = (0.10, 0.25, 0.50, 1.00)
SCHED = dict(stage1_epochs=5, stage1_lr=1e-3, stage2_max=60, stage2_lr=1e-4, patience=10, min_stage2=10, batch=32)
PILOT_SEED = 7
RUN_SEEDS = (42, 123, 456, 789, 2026)


def run_id(a):
    return f"{a.model}_{a.dataset}_{a.arm}_f{round(a.fraction * 100):03d}_s{a.seed}"


def code_hash():
    h = hashlib.sha256()
    for p in sorted((ROOT / "src").rglob("*.py")):
        h.update(p.relative_to(ROOT).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def worker_init(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


class EnergyMeter:
    """GPU power from NVML once a second; Wh integrated over [start, stop]."""

    def __init__(self):
        self.samples, self._stop, self.ok = [], threading.Event(), False
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nv, self._h, self.ok = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0), True
        except Exception as e:  # energy is secondary; record why it is missing
            self.error = repr(e)
        self.t0 = self.t1 = None

    def _loop(self):
        while not self._stop.is_set():
            try:
                w = self._nv.nvmlDeviceGetPowerUsage(self._h) / 1000.0
                self.samples.append((time.perf_counter(), w))
            except Exception:
                pass
            self._stop.wait(1.0)

    def __enter__(self):
        if self.ok:
            self._th = threading.Thread(target=self._loop, daemon=True)
            self._th.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self.ok:
            self._th.join(timeout=3)

    def wh(self):
        if not self.ok or self.t0 is None or self.t1 is None:
            return None
        s = [(t, w) for t, w in self.samples if self.t0 <= t <= self.t1]
        if len(s) < 2:
            return None
        t, w = np.array(s).T
        return float(np.trapezoid(w, t) / 3600.0)


def load_split(a):
    folder, cache_name, has_ext = DATA[a.dataset]
    path = SPLITS / ("pilot/" + folder if a.pilot else folder) / f"seed{a.seed}.csv"
    rows = read_csv(path)
    classes = PRIMARY_CLASSES if a.dataset != "munna" else sorted({r["cls"] for r in rows})
    part = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    part["train"] = [r for r in part["train"] if float(r["frac_min"]) <= a.fraction + 1e-9]
    return path, classes, part, cache_name, has_ext


def labels_of(rows, classes):
    return np.array([classes.index(r["cls"]) for r in rows], dtype=np.int64)


def make_loader(images, cache, rows, classes, transform, shuffle, a, gen=None):
    ds = CachedImages(images, cache.rows_to_indices(rows), labels_of(rows, classes), transform)
    return DataLoader(ds, batch_size=SCHED["batch"], shuffle=shuffle, num_workers=a.workers,
                      persistent_workers=a.workers > 0, pin_memory=True, drop_last=False,
                      worker_init_fn=worker_init, generator=gen)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out, ys = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(model(x.to(device, non_blocking=True)).float().cpu())
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


def train_epoch(model, loader, opt, scaler, mixer, device, clock, meter):
    models.train_mode(model)
    tot, n = 0.0, 0
    for x, y in loader:
        if clock["t0"] is None:  # timing starts at the first training batch
            torch.cuda.synchronize()
            clock["t0"] = meter.t0 = time.perf_counter()
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if mixer is not None:
            x, y = mixer(x, y)  # soft labels
        with torch.autocast("cuda", dtype=torch.float16):
            loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        tot += loss.item() * len(x)
        n += len(x)
    clock["images"] += n
    return tot / max(n, 1)


def fit(model, train_dl, val_dl, mixer, device, a, log):
    """Two-stage schedule; returns best state (lowest val loss over both stages) and summary."""
    scaler = torch.amp.GradScaler("cuda")
    clock = {"t0": None, "images": 0}
    best = {"loss": float("inf"), "state": None, "epoch": None}
    s1 = 1 if a.smoke else SCHED["stage1_epochs"]
    s2_max = 1 if a.smoke else SCHED["stage2_max"]
    min2 = 1 if a.smoke else SCHED["min_stage2"]
    epoch, since_best, stopped = 0, 0, "max_epochs"
    meter = EnergyMeter()
    with meter:
        for stage, n_ep, lr in ((1, s1, SCHED["stage1_lr"]), (2, s2_max, SCHED["stage2_lr"])):
            models.set_stage(model, stage)
            if stage == 2:
                since_best = 0  # patience counts stage-2 epochs only
            opt = torch.optim.Adam(models.trainable_params(model), lr=lr, weight_decay=0)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=SCHED["stage2_max"], eta_min=0) if stage == 2 else None
            for e in range(1, n_ep + 1):
                epoch += 1
                te = time.perf_counter()
                cur_lr = opt.param_groups[0]["lr"]
                tr_loss = train_epoch(model, train_dl, opt, scaler, mixer, device, clock, meter)
                if sched:
                    sched.step()
                torch.cuda.synchronize()
                ep_time = time.perf_counter() - te
                vlog, vy = predict(model, val_dl, device)
                vloss = float(F.cross_entropy(torch.from_numpy(vlog), torch.from_numpy(vy)))
                vm = M.classification_metrics(vlog, vy, vlog.shape[1])
                improved = vloss < best["loss"]
                if improved:
                    best = {"loss": vloss, "state": copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()}), "epoch": epoch}
                    since_best = 0
                else:
                    since_best += 1
                log.append({"epoch": epoch, "stage": stage, "lr": cur_lr, "train_loss": tr_loss, "val_loss": vloss,
                            "val_acc": vm["accuracy"], "val_macro_f1": vm["macro_f1"], "epoch_seconds": ep_time,
                            "best": int(improved)})
                print(f"  ep {epoch:3d} s{stage} train {tr_loss:.4f} val {vloss:.4f} acc {vm['accuracy']:.3f} "
                      f"f1 {vm['macro_f1']:.3f} {ep_time:.1f}s{' *' if improved else ''}", flush=True)
                if stage == 2 and e >= min2 and since_best >= SCHED["patience"]:
                    stopped = "early_stopping"
                    break
        torch.cuda.synchronize()
        clock["t1"] = meter.t1 = time.perf_counter()
    train_s = clock["t1"] - clock["t0"]
    summary = {"train_seconds": train_s, "epochs": epoch, "stopped": stopped, "best_epoch": best["epoch"],
               "best_val_loss": best["loss"], "train_images_seen": clock["images"],
               "images_per_second": clock["images"] / train_s, "energy_wh": meter.wh(),
               "mean_power_w": float(np.mean([w for _, w in meter.samples])) if meter.samples else None,
               "energy_note": None if meter.ok else getattr(meter, "error", "NVML unavailable")}
    return best, summary


@torch.no_grad()
def inference_ms(model, images_u8, device, warm=50, timed=500):
    """Batch size 1, fp32, median ms per image (input already on the GPU)."""
    model = copy.deepcopy(model).float().eval()
    tf = eval_transform()
    xs = [tf(images_u8[i % len(images_u8)].permute(2, 0, 1)).unsqueeze(0).to(device) for i in range(min(len(images_u8), 64))]
    for i in range(warm):
        model(xs[i % len(xs)])
    times = []
    for i in range(timed):
        torch.cuda.synchronize()
        t = time.perf_counter()
        model(xs[i % len(xs)])
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))


@torch.no_grad()
def corruption_eval(model, images, idx, y, device, T):
    """Test images: eval resize to 224 (uint8) -> corruption -> normalize -> model."""
    model.eval()
    gen = torch.Generator().manual_seed(0)
    base = torch.stack([resize224()(images[i].permute(2, 0, 1)) for i in idx])
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    out = {}
    for kind, levels in M.CORRUPTIONS.items():
        for sev, level in enumerate(levels, 1):
            logits = []
            for s in range(0, len(base), 64):
                x = (M.corrupt(base[s:s + 64], kind, level, gen) - mean) / std
                with torch.autocast("cuda", dtype=torch.float16):
                    logits.append(model(x.to(device)).float().cpu())
            lg = torch.cat(logits).numpy()
            m = M.classification_metrics(lg, y, lg.shape[1], T)
            out[f"{kind}_{sev}"] = {k: m[k] for k in ("accuracy", "macro_f1", "ece", "ece_ts", "nll")} | {"level": level}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", default="main", choices=["main", "a12", "a11", "d14", "pilot", "smoke"])
    ap.add_argument("--model", required=True, choices=sorted(models.MODELS))
    ap.add_argument("--dataset", required=True, choices=sorted(DATA))
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--fraction", required=True, type=float, choices=FRACTIONS)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--workers", type=int, default=2)  # fixed by the pilot (logs/pilot_2026-12-10.md)
    ap.add_argument("--pilot", action="store_true", help="seed-7 pilot splits; no test/external/corruption evaluation")
    ap.add_argument("--smoke", action="store_true", help="pilot + 1 epoch per stage; code check only")
    a = ap.parse_args(argv)
    if a.smoke:
        a.pilot, a.block = True, "smoke"
    elif a.pilot:
        a.block = "pilot"
    if a.pilot != (a.seed == PILOT_SEED):
        sys.exit(f"seed {PILOT_SEED} is for pilot/smoke runs only; reported runs use {RUN_SEEDS}")
    if not a.pilot and a.seed not in RUN_SEEDS:
        sys.exit(f"seed must be one of {RUN_SEEDS}")
    if not torch.cuda.is_available():
        sys.exit("CUDA GPU required (spec §8)")

    rid = run_id(a)
    exp_dir = ROOT / "experiments" / a.block / rid
    res_dir = (ROOT / "results" / a.block / rid) if a.pilot else (ROOT / "results" / "runs" / a.block / rid)
    if (res_dir / "metrics.json").exists() and not a.pilot:
        sys.exit(f"{rid}: already done ({res_dir})")
    exp_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(a.seed)
    device = torch.device("cuda")

    split_path, classes, part, cache_name, has_ext = load_split(a)
    cache = Cache(cache_name)
    images = torch.from_numpy(cache.images).share_memory_()
    gen = torch.Generator().manual_seed(a.seed)
    train_dl = make_loader(images, cache, part["train"], classes, train_transform(a.arm), True, a, gen)
    val_dl = make_loader(images, cache, part["val"], classes, eval_transform(), False, a)
    mixer = batch_mixer(a.arm, len(classes))
    model = models.build(a.model, len(classes)).to(device)

    config = {
        "run_id": rid, "block": a.block, "model": a.model, "weights": model.weights_name, "dataset": a.dataset,
        "arm": a.arm, "fraction": a.fraction, "seed": a.seed, "pilot": a.pilot, "smoke": a.smoke,
        "classes": classes, "n_train": len(part["train"]), "n_val": len(part["val"]), "n_test": len(part["test"]),
        "split_file": split_path.relative_to(ROOT).as_posix(),
        "split_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
        "schedule": SCHED, "unfreeze_from": model.unfreeze_from, "workers": a.workers,
        "spec": "configs/research_spec.md v1.0", "code_sha256": code_hash(),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "torchvision": __import__("torchvision").__version__, "numpy": np.__version__,
                     "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()},
        "gpu": torch.cuda.get_device_name(0), "host": platform.node(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (exp_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"{rid}: train {config['n_train']} val {config['n_val']} test {config['n_test']}", flush=True)

    log = []
    best, summary = fit(model, train_dl, val_dl, mixer, device, a, log)
    with open(exp_dir / "epochs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    model.load_state_dict(best["state"])
    if not a.pilot:
        (ROOT / "models").mkdir(exist_ok=True)
        torch.save(best["state"], ROOT / "models" / f"{a.block}__{rid}.pt")

    vlog, vy = predict(model, val_dl, device)
    T = M.fit_temperature(vlog, vy)
    out = {"config": config, "training": summary, "val": M.classification_metrics(vlog, vy, len(classes), T)}
    arrays = {"val_logits": vlog, "val_y": vy}
    out["inference_ms_bs1_fp32"] = inference_ms(model, images[torch.from_numpy(cache.rows_to_indices(part["val"]))], device)

    if not a.pilot:
        test_dl = make_loader(images, cache, part["test"], classes, eval_transform(), False, a)
        tlog, ty = predict(model, test_dl, device)
        out["test"] = M.classification_metrics(tlog, ty, len(classes), T)
        arrays |= {"test_logits": tlog, "test_y": ty}
        out["corruption"] = corruption_eval(model, images, cache.rows_to_indices(part["test"]), ty, device, T)
        if has_ext:
            ext_rows = read_csv(SPLITS / "external" / "external.csv")
            ext_cache = Cache("external")
            ext_dl = make_loader(torch.from_numpy(ext_cache.images).share_memory_(), ext_cache, ext_rows, classes, eval_transform(), False, a)
            elog, ey = predict(model, ext_dl, device)
            out["external"] = M.classification_metrics(elog, ey, len(classes), T)
            src = np.array([r["dataset"] for r in ext_rows])
            out["external_by_source"] = {s: M.classification_metrics(elog[src == s], ey[src == s], len(classes))
                                         for s in sorted(set(src))}
            arrays |= {"external_logits": elog, "external_y": ey}

    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    np.savez_compressed(res_dir / "logits.npz", **arrays)
    (res_dir / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    s = summary
    print(f"{rid}: done in {s['train_seconds']:.0f}s, {s['epochs']} epochs ({s['stopped']}), "
          f"best epoch {s['best_epoch']}, energy {s['energy_wh']} Wh, val macro-F1 {out['val']['macro_f1']:.3f}", flush=True)


if __name__ == "__main__":
    main()
