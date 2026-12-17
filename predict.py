import argparse

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image

from data import eval_transform
from models import load_checkpoint, target_layer


class GradCAM:
    def __init__(self, model, layer):
        self.model = model
        self.activations = None
        self.gradients = None
        layer.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self.activations = out.detach()
        if out.requires_grad:
            out.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self.gradients = grad.detach()

    def __call__(self, x, class_idx):
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            out = self.model(x)
            out[0, class_idx].backward()
        w = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.activations).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
        cam -= cam.min()
        cam /= cam.max() + 1e-8
        return cam.cpu().numpy()


class Predictor:
    def __init__(self, checkpoint, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, ckpt = load_checkpoint(checkpoint, self.device)
        self.classes = ckpt["classes"]
        self.model_name = ckpt["model_name"]
        self.img_size = ckpt["img_size"]
        self.metrics = ckpt.get("metrics", {})
        self.transform = eval_transform(self.img_size)
        self.cam = GradCAM(self.model, target_layer(self.model, self.model_name))

    def _tensor(self, image):
        return self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict(self, image, top_k=5):
        probs = torch.softmax(self.model(self._tensor(image)), 1)[0].cpu()
        k = min(top_k, len(self.classes))
        vals, idxs = probs.topk(k)
        return [(self.classes[i], float(v)) for v, i in zip(vals, idxs)]

    def gradcam(self, image, class_name=None, alpha=0.45):
        x = self._tensor(image)
        if class_name is None:
            with torch.no_grad():
                idx = int(self.model(x).argmax(1))
        else:
            idx = self.classes.index(class_name)
        cam = self.cam(x, idx)
        rgb = image.convert("RGB")
        heat = Image.fromarray((cam * 255).astype(np.uint8)).resize(rgb.size, Image.BILINEAR)
        colored = (colormaps["jet"](np.asarray(heat) / 255.0)[..., :3] * 255).astype(np.uint8)
        return Image.blend(rgb, Image.fromarray(colored), alpha)


def main():
    p = argparse.ArgumentParser(description="Rozpoznawanie pojazdu na zdjęciu")
    p.add_argument("images", nargs="+")
    p.add_argument("--model", default="models/best.pt")
    p.add_argument("--top-k", type=int, default=3)
    args = p.parse_args()
    predictor = Predictor(args.model)
    for path in args.images:
        with Image.open(path) as im:
            res = predictor.predict(im, args.top_k)
        print(f"{path}: " + ", ".join(f"{c} {p:.1%}" for c, p in res))


if __name__ == "__main__":
    main()
