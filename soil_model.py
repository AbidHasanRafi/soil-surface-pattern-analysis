"""Model loading and inference for the soil surface classifier (no Streamlit code here)."""
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageFont, ImageOps
from torchvision.transforms import v2

CLASS_COLORS = {"Gravel": (120, 130, 140), "Sand": (230, 180, 70), "Silt-Clay": (140, 90, 60)}


def build_model(arch, num_classes):
    """Same architecture code as the Kaggle training script."""
    m = tvm.get_model(arch, weights=None)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    return m


def load_landscape(src, short=448):
    """Identical to the training script: EXIF rotate, portrait -> landscape, short side = `short`."""
    im = Image.open(src)
    im.draft("RGB", (short, short))
    im = ImageOps.exif_transpose(im).convert("RGB")
    if im.height > im.width:
        im = im.rotate(90, expand=True)
    w, h = im.size
    im = im.resize((round(w * short / h), short), Image.LANCZOS)
    return np.array(im)  # writable copy (torch.from_numpy needs it)


class SoilClassifier:
    def __init__(self, model_dir, only="all"):
        """only: "all" = every model in model_config.json, "lightest" = smallest weight file only,
        or a list of arch names."""
        with open(os.path.join(model_dir, "model_config.json")) as f:
            self.cfg = json.load(f)
        self.classes = self.cfg["classes"]
        specs = [s for s in self.cfg["models"] if os.path.exists(os.path.join(model_dir, s["weights"]))]
        if only == "lightest":
            specs = sorted(specs, key=lambda s: os.path.getsize(os.path.join(model_dir, s["weights"])))[:1]
        elif only != "all":
            specs = [s for s in specs if s["arch"] in only]
        self.models = {}
        for spec in specs:
            path = os.path.join(model_dir, spec["weights"])
            m = build_model(spec["arch"], len(self.classes))
            sd = torch.load(path, map_location="cpu", weights_only=True)  # stored as float16 to save space
            m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
            self.models[spec["arch"]] = m.eval()
        if not self.models:
            raise FileNotFoundError(f"No weight files from model_config.json found in {model_dir}")
        self.tf = v2.Compose([
            v2.Resize((self.cfg["img_h"], self.cfg["img_w"]), antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(self.cfg["mean"], self.cfg["std"]),
        ])

    def load(self, src):
        return load_landscape(src, self.cfg["cache_short"])

    def _tensor(self, arr):
        return self.tf(torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1)).unsqueeze(0)

    @torch.no_grad()
    def predict(self, arr, archs):
        x = self._tensor(arr)
        return np.mean([self.models[a](x).softmax(1)[0].numpy() for a in archs], axis=0)

    def gradcam(self, arr, archs, class_idx):
        """Grad-CAM on the last convolutional block, averaged over the chosen models. Returns HxW in [0, 1]."""
        x = self._tensor(arr)
        cams = []
        for a in archs:
            model = self.models[a]
            store = {}
            h = model.features[-1].register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
            try:
                with torch.enable_grad():
                    out = model(x)
                    act = store["act"]
                    grad = torch.autograd.grad(out[0, class_idx], act)[0]
            finally:
                h.remove()
            cam = F.relu((grad.mean((2, 3), keepdim=True) * act).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
            cam = cam - cam.min()
            cams.append((cam / (cam.max() + 1e-8)).detach().numpy())
        return np.mean(cams, axis=0)

    def overlay(self, arr, cam, alpha=0.45):
        base = Image.fromarray(arr).resize((cam.shape[1], cam.shape[0]), Image.LANCZOS)
        heat = Image.fromarray((colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8))
        return Image.blend(base, heat, alpha)

    @torch.no_grad()
    def patch_map(self, arr, archs, grid):
        """Classify each cell of a grid x grid split. Returns (probs [grid, grid, C], annotated image)."""
        H, W = arr.shape[:2]
        ys = np.linspace(0, H, grid + 1).astype(int)
        xs = np.linspace(0, W, grid + 1).astype(int)
        probs = np.zeros((grid, grid, len(self.classes)))
        img = Image.fromarray(arr).convert("RGBA")
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        fs = max(12, H // (16 * grid))
        try:
            font = ImageFont.load_default(size=fs)
        except TypeError:  # Pillow < 10.1
            font = ImageFont.load_default()
        for r in range(grid):
            for c in range(grid):
                p = self.predict(arr[ys[r]:ys[r + 1], xs[c]:xs[c + 1]], archs)
                probs[r, c] = p
                k = int(p.argmax())
                col = CLASS_COLORS.get(self.classes[k], (255, 255, 255))
                box = (xs[c], ys[r], xs[c + 1] - 1, ys[r + 1] - 1)
                draw.rectangle(box, fill=col + (60,), outline=col + (255,), width=2)
                # percentage only: the colour identifies the class (legend shown in the app, in the UI language)
                label = f"{p[k]:.0%}"
                tw = draw.textlength(label, font=font)
                draw.rectangle((xs[c] + 4, ys[r] + 4, xs[c] + 12 + tw, ys[r] + 10 + fs), fill=col + (230,))
                draw.text((xs[c] + 8, ys[r] + 6), label, fill=(255, 255, 255, 255), font=font)
        return probs, Image.alpha_composite(img, layer).convert("RGB")
