"""One training loop for every PyTorch model (RNNs, CNNs, Transformers ...).

A model only has to provide:
  - net:          a torch.nn.Module whose forward(**batch) returns logits
                  (or an object with .logits, like Hugging Face models)
  - encode(texts) -> dict of tensors that is passed to net(**batch)
"""
import copy

import numpy as np
import torch
from torch import nn

from metrics import compute


def _logits(out):
    return out.logits if hasattr(out, "logits") else out


def _batches(n, batch_size, shuffle, rng):
    order = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, batch_size):
        yield order[i:i + batch_size]


@torch.no_grad()
def predict(net, encode, texts, batch_size=64, device="cpu"):
    net.eval()
    preds = []
    for idx in _batches(len(texts), batch_size, False, None):
        batch = {k: v.to(device) for k, v in encode([texts[i] for i in idx]).items()}
        preds += _logits(net(**batch)).argmax(-1).tolist()
    return preds


@torch.no_grad()
def predict_logits(net, encode, texts, batch_size=64, device="cpu"):
    """Raw scores [n_tweets, 2] instead of 0/1 (used to get a teacher's answers for teacher-student training)."""
    net.eval()
    out = []
    for idx in _batches(len(texts), batch_size, False, None):
        batch = {k: v.to(device) for k, v in encode([texts[i] for i in idx]).items()}
        out.append(_logits(net(**batch)).float().cpu())
    return torch.cat(out)


def train(net, encode, train_texts, train_labels, dev_texts, dev_labels, cfg, device="cpu", teacher_logits=None):
    """Trains with early stopping on dev macro-F1. Returns a list of per-epoch logs.

    teacher_logits: optional [n_train, 2] scores of a teacher model (teacher-student training). If given, the loss is
    distill_alpha * (loss vs the true label) + (1 - distill_alpha) * (how far the student's scores are from the
    teacher's), both softened by distill_temperature (Hinton et al., 2015). If None, training is unchanged.
    """
    rng = np.random.default_rng(cfg["seed"])
    labels = np.asarray(train_labels)
    net.to(device)

    weight = None
    if cfg["class_weights"]:
        counts = np.bincount(labels, minlength=2)
        weight = torch.tensor(len(labels) / (2 * np.maximum(counts, 1)), dtype=torch.float)
    loss_fn = nn.CrossEntropyLoss(weight=weight.to(device) if weight is not None else None)

    opt = torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"],
                            weight_decay=cfg["weight_decay"])
    steps_per_epoch = int(np.ceil(len(labels) / cfg["batch_size"]))
    # epochs: null = no fixed number of epochs: training stops only through `patience`
    # (and `max_epochs`, a safety limit). With no end point to decay towards, the learning rate
    # warms up linearly over the first `warmup_epochs` epochs, then stays constant.
    unlimited = cfg["epochs"] is None
    max_epochs = cfg["max_epochs"] if unlimited else cfg["epochs"]
    if unlimited:
        steps, warmup = None, int(cfg.get("warmup_epochs", 0) * steps_per_epoch)
    else:
        steps = cfg["epochs"] * steps_per_epoch
        warmup = int(cfg["warmup_ratio"] * steps)

    def lr_factor(step):  # constant LR, or linear warm-up then linear decay (or constant if unlimited)
        if warmup == 0:
            return 1.0
        if step < warmup:
            return (step + 1) / warmup
        if unlimited:
            return 1.0
        return max(0.0, (steps - step) / (steps - warmup))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)

    best_f1, best_state, bad_epochs, log = -1.0, None, 0, []
    for epoch in range(1, max_epochs + 1):
        net.train()
        total = 0.0
        for idx in _batches(len(labels), cfg["batch_size"], True, rng):
            batch = {k: v.to(device) for k, v in encode([train_texts[i] for i in idx]).items()}
            y = torch.tensor(labels[idx], device=device)
            logits = _logits(net(**batch))
            loss = loss_fn(logits, y)                        # loss vs the true label
            if teacher_logits is not None:                   # teacher-student: also match the teacher
                T, a = cfg["distill_temperature"], cfg["distill_alpha"]
                t = teacher_logits[torch.as_tensor(idx)].to(device)
                match = nn.functional.kl_div(nn.functional.log_softmax(logits / T, dim=-1),
                                             nn.functional.softmax(t / T, dim=-1),
                                             reduction="batchmean") * T * T
                loss = a * loss + (1 - a) * match
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(idx)

        dev_f1 = compute(dev_labels, predict(net, encode, dev_texts, cfg["batch_size"], device))["macro_f1"]
        log.append({"epoch": epoch, "train_loss": round(total / len(labels), 4), "dev_macro_f1": dev_f1})
        print(f"  epoch {epoch}: loss {log[-1]['train_loss']}  dev macro-F1 {dev_f1}")

        if dev_f1 > best_f1:
            best_f1, best_state, bad_epochs = dev_f1, copy.deepcopy(net.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["patience"]:
                print("  early stopping")
                break

    net.load_state_dict(best_state)
    return log
