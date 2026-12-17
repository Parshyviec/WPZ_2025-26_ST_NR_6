import argparse
import random
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from data import IMG_EXTENSIONS


def collect(root):
    root = Path(root)
    items = []
    for split_dir in [root / s for s in ("train", "val", "valid", "test")] if (root / "train").is_dir() else [root]:
        if not split_dir.is_dir():
            continue
        for cls_dir in sorted(d for d in split_dir.iterdir() if d.is_dir()):
            for f in cls_dir.rglob("*"):
                if f.suffix.lower() in IMG_EXTENSIONS:
                    items.append((split_dir.name if split_dir != root else "all", cls_dir.name, f))
    return items


def inspect_images(items):
    sizes, modes, broken = [], Counter(), []
    for _, _, f in items:
        try:
            with Image.open(f) as im:
                im.verify()
            with Image.open(f) as im:
                sizes.append(im.size)
                modes[im.mode] += 1
        except Exception:
            broken.append(f)
    return np.array(sizes), modes, broken


def plot_distribution(items):
    counts = Counter(c for _, c, _ in items)
    classes = sorted(counts, key=counts.get, reverse=True)
    fig, ax = plt.subplots(figsize=(max(7, len(classes) * 0.7), 4.5))
    bars = ax.bar(classes, [counts[c] for c in classes], color="#4C72B0")
    ax.bar_label(bars, fontsize=8)
    ax.set_title("Liczba zdjęć w klasach")
    ax.set_ylabel("Liczba zdjęć")
    plt.xticks(rotation=45, ha="right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    plt.show()


def plot_sizes(sizes):
    if len(sizes) == 0:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    a1.scatter(sizes[:, 0], sizes[:, 1], s=6, alpha=0.4)
    a1.set_xlabel("Szerokość [px]")
    a1.set_ylabel("Wysokość [px]")
    a1.set_title("Rozdzielczości zdjęć")
    a1.grid(alpha=0.3)
    a2.hist(sizes[:, 0] / sizes[:, 1], bins=40, color="#DD8452")
    a2.set_xlabel("Proporcje (szer./wys.)")
    a2.set_title("Rozkład proporcji obrazu")
    a2.grid(alpha=0.3)
    fig.tight_layout()
    plt.show()


def plot_samples(items, per_class=5, seed=0):
    rng = random.Random(seed)
    by_class = {}
    for _, c, f in items:
        by_class.setdefault(c, []).append(f)
    classes = sorted(by_class)[:12]
    fig, axes = plt.subplots(len(classes), per_class, figsize=(per_class * 2.2, len(classes) * 2.2), squeeze=False)
    for i, c in enumerate(classes):
        files = rng.sample(by_class[c], min(per_class, len(by_class[c])))
        for j in range(per_class):
            ax = axes[i, j]
            ax.axis("off")
            if j < len(files):
                with Image.open(files[j]) as im:
                    ax.imshow(im.convert("RGB"))
            if j == 0:
                ax.set_title(c, loc="left", fontsize=9)
    fig.suptitle("Przykładowe zdjęcia z każdej klasy")
    fig.tight_layout()
    plt.show()


def plot_mean_color(items, limit=300, seed=0):
    rng = random.Random(seed)
    by_class = {}
    for _, c, f in items:
        by_class.setdefault(c, []).append(f)
    classes = sorted(by_class)
    means = []
    for c in classes:
        files = rng.sample(by_class[c], min(limit, len(by_class[c])))
        arr = [np.asarray(Image.open(f).convert("RGB").resize((64, 64)), dtype=np.float32).mean((0, 1)) for f in files]
        means.append(np.mean(arr, 0) / 255)
    means = np.array(means)
    x = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(max(7, len(classes) * 0.8), 4.5))
    for k, (name, col) in enumerate(zip("RGB", ("#C44E52", "#55A868", "#4C72B0"))):
        ax.bar(x + (k - 1) * 0.27, means[:, k], 0.27, label=name, color=col)
    ax.set_xticks(x, classes, rotation=45, ha="right")
    ax.set_title("Średnia intensywność kanałów RGB w klasach")
    ax.legend()
    fig.tight_layout()
    plt.show()


def main():
    p = argparse.ArgumentParser(description="Analiza zbioru zdjęć pojazdów")
    p.add_argument("--data", required=True)
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args()

    items = collect(args.data)
    if not items:
        raise SystemExit("Nie znaleziono zdjęć. Oczekiwana struktura: <data>/<klasa>/*.jpg lub <data>/train|val|test/<klasa>/*.jpg")
    sizes, modes, broken = inspect_images(items)
    counts = Counter(c for _, c, _ in items)
    splits = Counter(s for s, _, _ in items)

    print(f"Liczba zdjęć: {len(items)}")
    print(f"Liczba klas: {len(counts)}")
    print(f"Podziały: {dict(splits)}")
    print("\nLiczność klas:")
    for c, n in counts.most_common():
        print(f"  {c:<25}{n:>7}  ({n / len(items):.1%})")
    print(f"\nWspółczynnik niezrównoważenia (max/min): {max(counts.values()) / min(counts.values()):.2f}")
    if len(sizes):
        print(f"Szerokość: min {sizes[:, 0].min()}  śr {sizes[:, 0].mean():.0f}  max {sizes[:, 0].max()}")
        print(f"Wysokość:  min {sizes[:, 1].min()}  śr {sizes[:, 1].mean():.0f}  max {sizes[:, 1].max()}")
    print(f"Tryby kolorów: {dict(modes)}")
    print(f"Uszkodzone pliki: {len(broken)}")
    for f in broken[:20]:
        print(f"  {f}")

    if not args.no_plot:
        valid = [it for it in items if it[2] not in set(broken)]
        plot_distribution(valid)
        plot_sizes(sizes)
        plot_samples(valid)
        plot_mean_color(valid)


if __name__ == "__main__":
    main()
