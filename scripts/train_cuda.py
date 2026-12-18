"""Fit the full AI-MAD ensembles on one CUDA device and save Keras weights.

Run after installing the project and a CUDA build of PyTorch. The notebooks
use the resulting checkpoints for evaluation, annealing and grid screening.
"""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path

if __name__ == "__main__":
    # The backend must be selected before importing Keras.
    os.environ.update(
        KERAS_BACKEND="torch", KERAS_TORCH_DEVICE="cuda:0",
        CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
    )

import numpy as np

from ai_mad.cli import RUNS, round_inputs
from ai_mad.data import CONTROL_SYSTEMS, SYSTEMS, prepare
from ai_mad.models import (
    CHECKPOINT_FORMAT, build_model, checkpoint_info, load_weights, manifest_hash,
    model_inputs, run_identity, save_weights,
)
from ai_mad.training import (
    _best_attempt, _check_cuda_member, _composition_folds, _settings, _validation_score, _write_json,
)

try:
    import torch
    from torch.nn import functional as F
except ImportError:
    torch = None


DEVICE = "cuda:0"
SEED = 42
BLOCK = 10
TASKS = {
    **{f"{system}-SDI": (system, "SDI", None) for system in SYSTEMS},
    **{f"design-{i}": ("steel", "SDI", i) for i in range(1, 5)},
    **{f"{system}-{target}": (system, target, None)
       for system in CONTROL_SYSTEMS for target in ("UTS", "UE")},
}


def forward(x, params, config, training):
    """Apply the channels-last CNN to independent networks on a leading axis."""
    weights = iter(params)
    count, batch = x.shape[:2]
    for block in config["model"]["convolutions"]:
        kernel, bias = next(weights), next(weights)
        length = x.size(2)
        zeros = x.new_zeros((count, batch, 1, x.size(-1)))
        padded = torch.cat((zeros, x, zeros), dim=2)
        patches = torch.cat((padded[:, :, :length], padded[:, :, 1:length + 1],
                             padded[:, :, 2:]), dim=3)
        product = torch.bmm(patches.flatten(1, 2), kernel.flatten(1, 2))
        x = F.elu(product.reshape(count, batch, length, -1) + bias[:, None, None, :])
        if block.get("layer_norm"):
            x = F.layer_norm(x, (x.size(-1),), eps=1e-3)
            x = x * next(weights)[:, None, None, :] + next(weights)[:, None, None, :]
        if "pool_size" in block:
            if block["pool_size"] != 2:
                raise ValueError("The CUDA implementation requires a pooling width of two.")
            end = 2 * (length // 2)
            left, right = x[:, :, :end:2], x[:, :, 1:end:2]
            x = torch.where(left >= right, left, right)
        if training and block.get("dropout"):
            x = F.dropout(x, block["dropout"], training=True)
    x = x.flatten(2)
    for _ in config["model"]["dense"]:
        x = F.elu(torch.bmm(x, next(weights)) + next(weights)[:, None, :])
    return (torch.bmm(x, next(weights)) + next(weights)[:, None, :]).squeeze(-1)


def initialize(config, seeds):
    import keras

    values = []
    for seed in seeds:
        keras.backend.clear_session(free_memory=False)
        keras.utils.set_random_seed(seed)
        model = build_model(config)
        if any(w.value.device.type != "cuda" for w in model.weights):
            raise RuntimeError("Keras did not initialize the model on CUDA.")
        values.append([w.value.detach().clone() for w in model.weights])
    return [torch.stack(group, 0) for group in zip(*values, strict=True)]


class ParallelFit:
    """One CUDA graph per block with separate Adam and early stopping states."""

    def __init__(self, config, weights, x, y, folds):
        self.cfg = config
        self.params = [w.detach().clone().requires_grad_() for w in weights]
        self.best_params = [w.clone() for w in weights]
        self.x, self.y = x, y
        self.batch = config["batch_size"]
        self.fit_rows, self.fit_mask = self.indices([f for f, _ in folds], self.batch)
        self.val, self.val_mask = self.indices([v for _, v in folds], 1)
        self.order = self.fit_rows.clone()
        self.batch_idx = self.fit_rows[:, :self.batch].clone()
        self.batch_mask = self.fit_mask[:, :self.batch].clone()
        count = len(folds)
        self.best = torch.full((count,), float("inf"), device=DEVICE)
        self.lr_best = self.best.clone()
        self.losses = self.best.clone()
        self.lr = torch.full((count,), 0.001, device=DEVICE)
        self.step = torch.zeros_like(self.lr)
        self.epochs = torch.zeros_like(self.lr, dtype=torch.long)
        self.best_epoch = torch.zeros_like(self.epochs)
        self.lr_wait = torch.zeros_like(self.epochs)
        self.active = torch.ones_like(self.epochs, dtype=torch.bool)
        self.sizes = [w[0].numel() for w in weights]
        self.first = torch.zeros((count, sum(self.sizes)), device=DEVICE)
        self.second = torch.zeros_like(self.first)

    @staticmethod
    def indices(rows, multiple):
        """Pad each fold to a common width, retaining a mask for its real rows."""
        width = ((max(map(len, rows)) + multiple - 1) // multiple) * multiple
        idx = np.zeros((len(rows), width), dtype=np.int64)
        mask = np.zeros_like(idx, dtype=bool)
        for i, row in enumerate(rows):
            idx[i, :len(row)] = row
            mask[i, :len(row)] = True
        return torch.as_tensor(idx, device=DEVICE), torch.as_tensor(mask, device=DEVICE)

    def train_batch(self):
        preds = forward(self.x[self.batch_idx], self.params, self.cfg, True)
        error = (preds - self.y[self.batch_idx]).square()
        count = self.batch_mask.sum(1)
        loss = (error * self.batch_mask).sum(1) / count.clamp_min(1)
        grads = torch.autograd.grad(loss.sum(), self.params)
        with torch.no_grad():
            self.update(grads, (count > 0) & self.active)

    def update(self, grads, enabled):
        # Keras Adam adds epsilon before correcting the second moment for bias.
        self.step.add_(enabled)
        scale = self.lr * (1 - 0.999**self.step).sqrt() / (1 - 0.9**self.step)
        g = torch.cat([v.flatten(1) for v in grads], dim=1)
        use = enabled[:, None]
        self.first.copy_(torch.where(use, self.first * 0.9 + g * 0.1, self.first))
        self.second.copy_(torch.where(use, self.second * 0.999 + g.square() * 0.001, self.second))
        update = self.first / (self.second.sqrt() + 1e-7) * torch.where(enabled, scale, 0)[:, None]
        for w, delta in zip(self.params, update.split(self.sizes, dim=1), strict=True):
            w.sub_(delta.view_as(w))

    def validate(self):
        preds = forward(self.x[self.val], self.params, self.cfg, False)
        loss = ((preds - self.y[self.val]).square() * self.val_mask).sum(1) / self.val_mask.sum(1)
        self.losses.copy_(loss)
        self.epochs.add_(self.active)
        improved = self.active & (loss < self.best)
        self.best.copy_(torch.where(improved, loss, self.best))
        self.best_epoch.copy_(torch.where(improved, self.epochs, self.best_epoch))
        for saved, live in zip(self.best_params, self.params, strict=True):
            use = improved.view(len(improved), *([1] * (live.ndim - 1)))
            saved.copy_(torch.where(use, live, saved))
        if self.cfg["lr_patience"]:
            better = loss < self.lr_best - 1e-4
            self.lr_best.copy_(torch.where(better, loss, self.lr_best))
            self.lr_wait.copy_(torch.where(better, 0, self.lr_wait + 1))
            reduce = (self.lr_wait >= self.cfg["lr_patience"]) & (self.lr > 1e-6)
            self.lr.copy_(torch.where(reduce, (self.lr * 0.5).clamp_min(1e-6), self.lr))
            self.lr_wait.masked_fill_(reduce, 0)
        self.active.logical_and_(self.epochs - self.best_epoch < self.cfg["patience"])

    def epoch(self):
        # Padded entries stay at the end of each permutation and contribute zero loss.
        keys = torch.rand(self.fit_rows.shape, device=DEVICE).masked_fill_(~self.fit_mask, 2.)
        self.order.copy_(self.fit_rows.gather(1, keys.argsort(dim=1)))
        for start in range(0, self.fit_rows.shape[1], self.batch):
            self.batch_idx.copy_(self.order[:, start:start + self.batch])
            self.batch_mask.copy_(self.fit_mask[:, start:start + self.batch])
            self.train_batch()
        with torch.no_grad():
            self.validate()

    def fit(self, weights, seed):
        # Warm up on a side stream and restore the exact initial state before capture.
        stream = torch.cuda.current_stream()
        for _ in range(3):
            self.epoch()
        torch.cuda.synchronize()
        with torch.no_grad():
            for w, w0 in zip(self.params, weights, strict=True):
                w.copy_(w0)
            self.best.fill_(float("inf"))
            self.lr_best.fill_(float("inf"))
            self.lr.fill_(0.001)
            self.active.fill_(True)
            for state in (self.step, self.epochs, self.best_epoch, self.lr_wait, self.first, self.second):
                state.zero_()
        torch.cuda.manual_seed(seed)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.epoch()
        for epoch in range(1, self.cfg["epochs"] + 1):
            graph.replay()
            if epoch % 10 == 0 or epoch in (1, self.cfg["epochs"]):
                if not self.losses.isfinite().all().item():
                    raise ValueError("Non-finite validation loss.")
                if not self.active.any().item():
                    break
        torch.cuda.synchronize()
        pred = forward(self.x[self.val], self.best_params, self.cfg, False)
        return [t.cpu().numpy() for t in (pred, self.best, self.best_epoch, self.epochs)]


def fit_block(config, members, folds, features, targets, raw_y, directory, digest):
    # Recreate a partially saved block in full to preserve its random number stream.
    count = config["attempts"]
    jobs = [(m, a) for m in members for a in range(count)]
    seeds = [SEED + count * m + a for m, a in jobs]
    weights = initialize(config, seeds)
    fit = ParallelFit(config, weights, features, targets, [folds[m] for m, _ in jobs])
    pred, losses, best_epochs, stops = fit.fit(weights, seeds[0])
    native = build_model(config)
    for slot, member in enumerate(members):
        if checkpoint_info(directory, member, digest) is not None:
            continue
        _, val = folds[member]
        actual = raw_y[val]
        attempts = []
        for j in range(slot * count, (slot + 1) * count):
            p = pred[j, :len(val)]
            if not np.isfinite(p).all() or not 1 <= best_epochs[j] <= stops[j] <= config["epochs"]:
                raise ValueError(f"Invalid training result for seed {seeds[j]}.")
            if not np.isclose(np.mean((p - actual)**2), losses[j], rtol=2e-5, atol=1e-6):
                raise ValueError("Validation loss disagrees with restored weights.")
            attempts.append({
                "seed": seeds[j], "best_epoch": int(best_epochs[j]), "epochs": int(stops[j]),
                "validation_mse": float(losses[j]), "validation_pearson_r2": _validation_score(p, actual),
            })
        best = _best_attempt(attempts)
        idx = slot * count + best
        checkpoint = directory / f"member_{member:03d}.npz"
        temporary = checkpoint.with_suffix(".tmp.npz")
        native.set_weights([w[idx].cpu().numpy() for w in fit.best_params])
        save_weights(native, temporary)
        sha = hashlib.sha256(temporary.read_bytes()).hexdigest()
        load_weights(native, temporary, sha256=sha)
        with torch.no_grad():
            check = native(features[val], training=False).reshape(-1).cpu().numpy()
        np.testing.assert_allclose(check, pred[idx, :len(val)], atol=5e-4, rtol=1e-4)
        temporary.replace(checkpoint)
        _write_json(checkpoint.with_suffix(".json"), {
            "member": member, "manifest_sha256": digest, "validation_rows": val.tolist(),
            "attempts": attempts, "selected_attempt": best, "sha256": sha,
        })


def run_task(name, output, remaining):
    import keras

    system, target, number = TASKS[name]
    if number is None:
        suffix = "-full-reference" if target == "SDI" else ""
        folder = output / "evaluation" / system / target / f"full-seed{SEED}{suffix}"
        frame, _ = prepare(system, folder, target=target)
    else:
        folder = output / "design" / system / target / f"round-{number}" / f"full-seed{SEED}"
        frame = round_inputs(number, folder)
    config = _settings(system, demo=False)
    manifest = {
        **run_identity(system, target, "design" if number else "evaluation", number),
        "seed": SEED, "demo": False, "backend": "torch", "device": DEVICE,
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "keras": keras.__version__, "numpy": np.__version__,
        "precision": "float32", "checkpoint_format": CHECKPOINT_FORMAT,
        "execution": "batched CUDA graphs, independent Keras CNNs, Adam with Keras epsilon",
        "folds_per_batch": BLOCK,
        "training_sha256": hashlib.sha256(frame.to_numpy(dtype="<f8").tobytes()).hexdigest(),
        **config,
    }
    directory = folder / "models"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "training.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"Incompatible training run at {directory}. Choose a new --output.")
    else:
        if any(directory.glob("member_*")):
            raise ValueError(f"Existing checkpoints lack {path}. Choose a new --output.")
        _write_json(path, manifest)
    digest = manifest_hash(manifest)
    raw_x = frame[config["features"]].to_numpy(float)
    raw_y = frame[target].to_numpy(float)
    folds = list(_composition_folds(raw_x, config, SEED))
    features = torch.tensor(model_inputs(config, raw_x), device=DEVICE)
    targets = torch.tensor(raw_y, dtype=torch.float32, device=DEVICE)
    for first in range(0, len(folds), BLOCK):
        members = range(first, min(first + BLOCK, len(folds)))
        if any(checkpoint_info(directory, m, digest) is None for m in members):
            if remaining == 0:
                return 0
            print(f"{name} training members {first + 1}-{members.stop} of {len(folds)}", flush=True)
            fit_block(config, members, folds, features, targets, raw_y, directory, digest)
            if remaining is not None:
                remaining -= 1
            gc.collect()
            torch.cuda.empty_cache()
        for member in members:
            record = checkpoint_info(directory, member, digest)
            _check_cuda_member(record, manifest, member, folds[member][1])
        print(f"{name} verified {members.stop}/{len(folds)} members", flush=True)
    return remaining


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", nargs="+", choices=TASKS, default=list(TASKS),
                        help="Train only the specified models, in the order listed.")
    parser.add_argument("--output", type=Path, default=RUNS / "notebooks" / "walkthrough",
                        help="Parent directory for evaluation and design runs.")
    parser.add_argument("--max-blocks", type=int, help="Stop after the specified number of new batches. Each batch processes 10 folds from repeated five-fold cross-validation.")
    args = parser.parse_args()
    if args.max_blocks is not None and args.max_blocks < 1:
        parser.error("--max-blocks must be positive.")
    if torch is None or not torch.cuda.is_available():
        parser.error("Install a CUDA build of PyTorch and make an NVIDIA GPU visible.")
    import keras

    if keras.backend.backend() != "torch":
        parser.error("Start a fresh Python process with the Keras torch backend.")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_stream(torch.cuda.Stream())
    remaining = args.max_blocks
    for name in args.task:
        remaining = run_task(name, args.output, remaining)
        if remaining == 0:
            print("Block limit reached. Repeat without --max-blocks to finish any remaining fits.")
            break


if __name__ == "__main__":
    main()
