import copy

import numpy as np
import torch
from torch import nn

from metrics import compute


# Hugging Face models return an object with .logits, our own networks return the logits directly
def _logits(output):
    # a Hugging Face output object keeps the logits in .logits
    if hasattr(output, "logits"):
        return output.logits
    return output


# Row numbers of each batch, in a random order when shuffle is True
def _batches(n, batch_size, shuffle, rng):
    if shuffle:
        order = rng.permutation(n)
    else:
        order = np.arange(n)
    # cut the row numbers into pieces of batch_size (the last one can be smaller)
    for start in range(0, n, batch_size):
        yield order[start:start + batch_size]


# Encode the texts of these rows and move the tensors to the device
def _encode_rows(encode, texts, rows, device):
    batch_texts = []
    for i in rows:
        batch_texts.append(texts[i])
    batch = encode(batch_texts)
    # every tensor of the batch (e.g. x, or input_ids and attention_mask) goes to the device
    on_device = {}
    for name, tensor in batch.items():
        on_device[name] = tensor.to(device)
    return on_device


# Predicted class (0 or 1) of every text
@torch.no_grad()
def predict(net, encode, texts, batch_size=64, device="cpu"):
    net.eval()
    predictions = []
    # batches in the original order, so the predictions match the texts
    for rows in _batches(len(texts), batch_size, False, None):
        logits = _logits(net(**_encode_rows(encode, texts, rows, device)))
        predictions += logits.argmax(-1).tolist()
    return predictions


# Raw scores [tweets, 2] instead of 0/1 (a teacher's answers for teacher-student training)
@torch.no_grad()
def predict_logits(net, encode, texts, batch_size=64, device="cpu"):
    net.eval()
    scores = []
    for rows in _batches(len(texts), batch_size, False, None):
        logits = _logits(net(**_encode_rows(encode, texts, rows, device)))
        scores.append(logits.float().cpu())
    return torch.cat(scores)


# Weight of each class = tweets / (2 * tweets of that class), so the rare offensive class counts more in the loss
def _class_weights(labels):
    # number of tweets of class 0 and of class 1 (np.maximum avoids a division by 0)
    counts = np.bincount(labels, minlength=2)
    return torch.tensor(len(labels) / (2 * np.maximum(counts, 1)), dtype=torch.float)


# Learning-rate factor at a step: constant without warm-up,
# otherwise it rises linearly during the warm-up and then falls linearly to 0 at the last step.
# steps=None (no fixed number of epochs): there is no last step, so after the warm-up it stays constant
def _lr_factor(step, warmup, steps):
    # no warm-up: the learning rate stays the same
    if warmup == 0:
        return 1.0
    # during the warm-up it goes up from almost 0 to the full rate
    if step < warmup:
        return (step + 1) / warmup
    if steps is None:
        return 1.0
    return max(0.0, (steps - step) / (steps - warmup))


# Teacher-student loss (Hinton et al., 2015): how far the student's scores are from the teacher's,
# both softened by the temperature T
def _distill_loss(logits, teacher, T):
    student = nn.functional.log_softmax(logits / T, dim=-1)
    target = nn.functional.softmax(teacher / T, dim=-1)
    return nn.functional.kl_div(student, target, reduction="batchmean") * T * T


# The training loop shared by every model. The model gives the network (net) and encode(texts) -> dict of tensors.
# After every epoch the val (dev) macro-F1 is measured; training stops after `patience` epochs without a better one,
# and the weights of the best epoch are put back. Returns one log entry per epoch.
# teacher_logits: optional [train tweets, 2] scores of a teacher model (see predict_logits). With it the loss is
# distill_alpha * (loss vs the true label) + (1 - distill_alpha) * (distance to the teacher's scores)
def train(net, encode, train_texts, train_labels, dev_texts, dev_labels, cfg, device="cpu", teacher_logits=None):
    rng = np.random.default_rng(cfg["seed"])
    labels = np.asarray(train_labels)
    net.to(device)

    # with class_weights the loss counts the rare offensive tweets more
    weight = None
    if cfg["class_weights"]:
        weight = _class_weights(labels).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)

    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    steps_per_epoch = int(np.ceil(len(labels) / cfg["batch_size"]))
    # epochs: null = no fixed number of epochs, training ends through `patience` only
    # (max_epochs is a safety limit); the warm-up then lasts `warmup_epochs` epochs
    if cfg["epochs"] is None:
        max_epochs = cfg["max_epochs"]
        steps = None
        warmup = int(cfg.get("warmup_epochs", 0) * steps_per_epoch)
    else:
        max_epochs = cfg["epochs"]
        # total number of optimizer steps = epochs * batches per epoch
        steps = cfg["epochs"] * steps_per_epoch
        warmup = int(cfg["warmup_ratio"] * steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: _lr_factor(step, warmup, steps))

    best_f1 = -1.0
    best_state = None
    bad_epochs = 0
    log = []
    for epoch in range(1, max_epochs + 1):
        net.train()
        total_loss = 0.0
        # one pass over the training tweets in a new random order
        for rows in _batches(len(labels), cfg["batch_size"], True, rng):
            batch = _encode_rows(encode, train_texts, rows, device)
            y = torch.tensor(labels[rows], device=device)
            logits = _logits(net(**batch))
            loss = loss_fn(logits, y)
            # teacher-student: also move towards the teacher's scores of these tweets
            if teacher_logits is not None:
                teacher = teacher_logits[torch.as_tensor(rows)].to(device)
                match = _distill_loss(logits, teacher, cfg["distill_temperature"])
                loss = cfg["distill_alpha"] * loss + (1 - cfg["distill_alpha"]) * match
            optimizer.zero_grad()
            loss.backward()
            # cut very large gradients, so one bad batch cannot ruin the weights
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * len(rows)  # the loss is a batch mean, so weigh it by the batch size

        # score on the val tweets after every epoch
        dev_f1 = compute(dev_labels, predict(net, encode, dev_texts, cfg["batch_size"], device))["macro_f1"]
        log.append({"epoch": epoch, "train_loss": round(total_loss / len(labels), 4), "dev_macro_f1": dev_f1})
        print(f"  epoch {epoch}: loss {log[-1]['train_loss']}  dev macro-F1 {dev_f1}")

        # a better epoch: keep a copy of its weights; otherwise stop after `patience` epochs without one
        if dev_f1 > best_f1:
            best_f1 = dev_f1
            best_state = copy.deepcopy(net.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["patience"]:
                print("  early stopping")
                break

    # put back the weights of the best epoch
    net.load_state_dict(best_state)
    return log
