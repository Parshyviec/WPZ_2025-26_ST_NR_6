import sys
from pathlib import Path
from collections import Counter
from PIL import Image
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
names = ["bus", "car", "motorcycle", "truck"]
stats = Counter()
for split in ("train", "val", "test"):
    for img_path in sorted((src / split / "images").iterdir()):
        lbl = src / split / "labels" / (img_path.stem + ".txt")
        if not lbl.exists():
            continue
        im = Image.open(img_path).convert("RGB")
        W, H = im.size
        for k, line in enumerate(lbl.read_text().split("\n")):
            parts = line.split()
            if len(parts) < 5:
                continue
            c, x, y, w, h = int(parts[0]), *map(float, parts[1:5])
            bw, bh = w * W, h * H
            if min(bw, bh) < 40:
                continue
            pad = 0.08
            x0, y0 = max(0, (x - w / 2 - pad * w) * W), max(0, (y - h / 2 - pad * h) * H)
            x1, y1 = min(W, (x + w / 2 + pad * w) * W), min(H, (y + h / 2 + pad * h) * H)
            out = dst / split / names[c]
            out.mkdir(parents=True, exist_ok=True)
            im.crop((x0, y0, x1, y1)).save(out / f"{img_path.stem[:40]}_{k}.jpg", quality=92)
            stats[(split, names[c])] += 1
for k in sorted(stats): print(k, stats[k])
