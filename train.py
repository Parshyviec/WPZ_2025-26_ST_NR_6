import argparse
import copy
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from data import build_loaders, class_weights
from evaluate import evaluate_model, plot_confusion_matrix, print_report
from models import MODEL_NAMES, backbone_params, build_model, save_checkpoint


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=scaler is not None):
                out = model(x)
                loss = criterion(out, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
    return total_loss / max(n, 1), correct / max(n, 1)


def plot_history(history, title):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    a1.plot(epochs, history["train_loss"], label="trening")
    a1.plot(epochs, history["val_loss"], label="walidacja")
    a1.set_title("Funkcja straty")
    a1.set_xlabel("Epoka")
    a1.legend()
    a1.grid(alpha=0.3)
    a2.plot(epochs, history["train_acc"], label="trening")
    a2.plot(epochs, history["val_acc"], label="walidacja")
    a2.set_title("Dokładność")
    a2.set_xlabel("Epoka")
    a2.legend()
    a2.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dl, val_dl, test_dl, classes, train_targets = build_loaders(args.data, args.img_size, args.batch_size, args.workers, args.seed)
    print(f"Urządzenie: {device}")
    print(f"Klasy ({len(classes)}): {classes}")
    print(f"Trening: {len(train_dl.dataset)}  Walidacja: {len(val_dl.dataset)}  Test: {len(test_dl.dataset)}")

    model = build_model(args.model, len(classes), args.pretrained).to(device)
    print(f"Model: {args.model}  parametry: {sum(p.numel() for p in model.parameters()):,}")

    weights = class_weights(train_targets, len(classes)).to(device) if args.balance else None
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)

    backbone = backbone_params(model, args.model)
    if backbone and args.pretrained:
        ids = set(id(p) for p in backbone)
        head = [p for p in model.parameters() if id(p) not in ids]
        optimizer = torch.optim.AdamW([
            {"params": backbone, "lr": args.lr * 0.1},
            {"params": head, "lr": args.lr},
        ], weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler() if device.type == "cuda" else None

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc, best_state, patience = -1.0, None, 0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tl, ta = run_epoch(model, train_dl, criterion, device, optimizer, scaler)
        vl, va = run_epoch(model, val_dl, criterion, device)
        scheduler.step()
        for k, v in zip(history, (tl, ta, vl, va)):
            history[k].append(v)
        mark = ""
        if va > best_acc:
            best_acc, best_state, patience = va, copy.deepcopy(model.state_dict()), 0
            save_checkpoint(out_path, model, args.model, classes, args.img_size, history)
            mark = "  *"
        else:
            patience += 1
        print(f"Epoka {epoch:3d}/{args.epochs}  loss {tl:.4f}/{vl:.4f}  acc {ta:.4f}/{va:.4f}  {time.time() - t0:.1f}s{mark}")
        if patience >= args.patience:
            print(f"Wczesne zatrzymanie po {epoch} epokach")
            break

    model.load_state_dict(best_state)
    y_true, y_pred, _ = evaluate_model(model, test_dl, device)
    metrics = print_report(y_true, y_pred, classes)
    metrics["best_val_acc"] = best_acc
    save_checkpoint(out_path, model, args.model, classes, args.img_size, history, metrics)
    print(f"Zapisano model: {out_path}")

    if not args.no_plot:
        plot_history(history, f"Przebieg uczenia – {args.model}")
        plot_confusion_matrix(y_true, y_pred, classes, f"Macierz pomyłek (test) – {args.model}")


def parse_args():
    p = argparse.ArgumentParser(description="Trening modelu rozpoznawania pojazdów")
    p.add_argument("--data", required=True)
    p.add_argument("--model", choices=MODEL_NAMES, default="cnn")
    p.add_argument("--pretrained", action="store_true")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--balance", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="models/best.pt")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
