# helper_lib/api.py 
from fastapi import FastAPI, UploadFile, File, HTTPException
import io
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from .model import get_model, DCGANGenerator

import spacy
import os, base64
from io import BytesIO
from fastapi import HTTPException
from torchvision.utils import make_grid
from .checkpoints import load_checkpoint

app = FastAPI()

# Optional singletons
_svc = None           # classifier service (leave as-is if you already have it)
_G: DCGANGenerator | None = None
_G_ckpt: str | None = None

@app.on_event("startup")
def _startup():
    global _svc, _G, _G_ckpt

    # ---- Classifier (optional) ----
    cls_ckpt = os.getenv("CLASSIFIER_CKPT")
    if cls_ckpt and os.path.exists(cls_ckpt):
        # your existing classifier init here (kept intact)
        from .model import get_model
        from .checkpoints import load_checkpoint as _load_ckpt
        import torch.nn.functional as F
        from PIL import Image
        class ClassifierService:
            # ... (your existing implementation) ...
            pass
        _svc = ClassifierService(checkpoint_path=cls_ckpt)
    else:
        _svc = None  # not loaded

    # ---- GAN Generator (optional) ----
    _G_ckpt = os.getenv("GAN_G_CKPT")
    if _G_ckpt and os.path.exists(_G_ckpt):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _G = DCGANGenerator(z_dim=100)
        _ = load_checkpoint(_G, optimizer=None, checkpoint_path=_G_ckpt, device=device)
        _G.to(device).eval()
    else:
        _G = None
        _G_ckpt = None

@app.get("/health")
def health():
    return {
        "status": "ok",
        "classifier_loaded": _svc is not None,
        "gan_loaded": _G is not None,
        "classifier_ckpt": os.getenv("CLASSIFIER_CKPT"),
        "gan_ckpt": _G_ckpt,
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...), topk: int = 3):
    if _svc is None:
        raise HTTPException(status_code=503, detail="Classifier not loaded (set CLASSIFIER_CKPT).")
    content = await file.read()
    return _svc.predict_bytes(content, topk=topk)

@app.get("/gan/generate")
def gan_generate(n: int = 16, z_dim: int = 100, nrow: int = 4):
    if _G is None:
        raise HTTPException(status_code=503, detail="GAN generator not loaded (set GAN_G_CKPT).")
    device = next(_G.parameters()).device
    with torch.no_grad():
        z = torch.randn(n, z_dim, device=device)
        imgs = _G(z).cpu()  # [-1,1]
        grid = make_grid(imgs, nrow=nrow, normalize=True, value_range=(-1, 1))
        buf = BytesIO()
        transforms.ToPILImage()(grid).save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return {"image_base64": b64, "n": n, "z_dim": z_dim, "nrow": nrow}
