import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from data import build_loaders


@torch.no_grad()
def evaluate_model(model, loader, device):
    model.eval()
    y_true, y_pred, probs = [], [], []
    for x, y in loader:
        p = torch.softmax(model(x.to(device)), 1).cpu()
        probs.append(p)
        y_pred += p.argmax(1).tolist()
        y_true += y.tolist()
    return np.array(y_true), np.array(y_pred), torch.cat(probs).numpy() if probs else np.empty((0,))


def print_report(y_true, y_pred, classes):
    labels = list(range(len(classes)))
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    print("\nWyniki na zbiorze testowym")
    print(f"Dokładność: {acc:.4f}   F1 (macro): {f1:.4f}\n")
    print(classification_report(y_true, y_pred, labels=labels, target_names=classes, digits=4, zero_division=0))
    return {"test_acc": float(acc), "test_f1_macro": float(f1)}


def plot_confusion_matrix(y_true, y_pred, classes, title="Macierz pomyłek"):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    cm_norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    size = max(6, len(classes) * 0.6)
    fig, ax = plt.subplots(figsize=(size + 1, size))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predykcja")
    ax.set_ylabel("Rzeczywista klasa")
    ax.set_title(title)
    if len(classes) <= 20:
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=8)
    fig.tight_layout()
    plt.show()


def plot_comparison(results):
    names = list(results)
    acc = [results[n]["test_acc"] for n in names]
    f1 = [results[n]["test_f1_macro"] for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(max(6, len(names) * 2), 4.5))
    ax.bar(x - 0.2, acc, 0.4, label="Dokładność")
    ax.bar(x + 0.2, f1, 0.4, label="F1 macro")
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1)
    ax.set_title("Porównanie modeli (zbiór testowy)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    plt.show()


def main():
    from models import load_checkpoint
    p = argparse.ArgumentParser(description="Ewaluacja i porównanie modeli")
    p.add_argument("--data", required=True)
    p.add_argument("--checkpoints", nargs="+", default=["models/best.pt"])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}
    for path in args.checkpoints:
        model, ckpt = load_checkpoint(path, device)
        _, _, test_dl, classes, _ = build_loaders(args.data, ckpt["img_size"], args.batch_size, args.workers, args.seed)
        if classes != ckpt["classes"]:
            raise ValueError(f"Klasy w danych różnią się od klas modelu {path}")
        print(f"\n=== {path} ({ckpt['model_name']}) ===")
        y_true, y_pred, _ = evaluate_model(model, test_dl, device)
        results[f"{ckpt['model_name']}\n{path}"] = print_report(y_true, y_pred, classes)
        if not args.no_plot:
            plot_confusion_matrix(y_true, y_pred, classes, f"Macierz pomyłek – {ckpt['model_name']}")
    if len(results) > 1 and not args.no_plot:
        plot_comparison(results)


if __name__ == "__main__":
    main()
