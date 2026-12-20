"""
Logika inti aplikasi CBMIR (tanpa Streamlit).

Alur identik dengan notebook CBMIR_CodeOcean.ipynb:
  1. Citra dibaca grayscale, di-resize 224x224 (INTER_AREA), tanpa CLAHE.
  2. Citra diduplikasi menjadi 3 kanal, dinormalisasi sesuai model, lalu diubah menjadi embedding.
  3. Embedding dinormalisasi L2, sehingga cosine similarity = dot product.
  4. Seluruh embedding database diurutkan menurut kemiripan; K teratas dikembalikan.
"""
from __future__ import annotations

import io
import json
import os
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from PIL import Image, ImageDraw

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("CBMIR_DATA_DIR", APP_DIR / "data"))
THUMB_DIR = Path(os.environ.get("CBMIR_THUMB_DIR", APP_DIR / "assets" / "thumbs"))
IMAGES_DIR = Path(os.environ.get("CBMIR_IMAGES_DIR", APP_DIR / "dataset"))

IMG_SIZE = 224
DEFAULT_PIXEL_SIZE = 32
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DINO_ID = "facebook/dinov2-base"
BIOMEDCLIP_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
IMG_EXT = {".jpeg", ".jpg", ".png"}

SCENARIOS = {
    "S0": dict(
        name="Baseline piksel",
        dim=None,  # bergantung PIXEL_SIZE (32x32 = 1024)
        short="Pembanding sederhana tanpa deep learning",
        desc="Citra diperkecil menjadi 32×32 piksel, diratakan, lalu dikurangi rata-rata kecerahannya. "
             "Dipakai sebagai pembanding: seberapa jauh model deep learning melampaui cara paling sederhana.",
    ),
    "S1": dict(
        name="DenseNet201",
        dim=1920,
        short="CNN pretrained ImageNet",
        desc="Jaringan saraf konvolusi yang sudah dilatih pada jutaan foto umum (ImageNet). "
             "Bagian penentu kelas dibuang; yang dipakai adalah ringkasan fitur visualnya (1.920 angka).",
    ),
    "S2": dict(
        name="DINOv2",
        dim=768,
        short="Vision Transformer self-supervised",
        desc="Model Vision Transformer yang belajar sendiri mengenali pola visual tanpa label. "
             "Ringkasan citra diambil dari token CLS (768 angka).",
    ),
    "S3": dict(
        name="BiomedCLIP",
        dim=512,
        short="Vision Transformer untuk gambar biomedis",
        desc="Model yang dilatih pada pasangan gambar dan teks biomedis (PMC-15M), sehingga lebih akrab "
             "dengan citra medis. Ringkasan citra berukuran 512 angka.",
    ),
}


def l2norm(a: np.ndarray) -> np.ndarray:
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)


# --------------------------------------------------------------------------- index
@dataclass
class Index:
    emb: np.ndarray
    y: np.ndarray
    paths: np.ndarray
    key: str
    class_names: list
    cfg: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.emb.shape[0])

    @property
    def dim(self) -> int:
        return int(self.emb.shape[1])

    @property
    def model_name(self) -> str:
        return SCENARIOS[self.key]["name"]

    @property
    def class_share(self) -> dict:
        counts = np.bincount(self.y, minlength=len(self.class_names))
        return {self.class_names[i]: 100.0 * counts[i] / counts.sum() for i in range(len(self.class_names))}


def index_file() -> Path:
    return DATA_DIR / "index_cbmir.npz"


@lru_cache(maxsize=1)
def load_index() -> Index | None:
    """Muat index hasil notebook. Mengembalikan None bila berkas belum dipasang."""
    f = index_file()
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=True)  # berkas lokal buatan sendiri; pickle dibutuhkan bila path tersimpan bertipe object
    emb = z["emb"].astype("float32")
    y = z["y"].astype(int)
    paths = np.asarray([str(p) for p in z["paths"]])
    if not (len(emb) == len(y) == len(paths)):
        raise ValueError("Isi index_cbmir.npz tidak konsisten (emb, y, dan paths harus sama panjang).")

    cfg = {}
    cf = DATA_DIR / "run_config.json"
    if cf.exists():
        cfg = json.loads(cf.read_text(encoding="utf-8"))
    ps = int(cfg.get("cfg", {}).get("PIXEL_SIZE", DEFAULT_PIXEL_SIZE))
    dim_to_key = {ps * ps: "S0", 1920: "S1", 768: "S2", 512: "S3"}

    key = dim_to_key.get(emb.shape[1])
    if key is None:
        raise ValueError(f"Dimensi embedding {emb.shape[1]} tidak dikenali (harus {sorted(dim_to_key)}).")
    # Dimensi index adalah sumber kebenaran: embedding query harus satu ruang dengan database.
    class_names = cfg.get("class_names") or ["NORMAL", "PNEUMONIA"]
    return Index(emb=l2norm(emb), y=y, paths=paths, key=key, class_names=list(class_names), cfg=cfg)


# --------------------------------------------------------------------------- query
def decode_upload(data: bytes):
    """Baca berkas unggahan -> (gray224 uint8, info). Melempar ValueError bila bukan citra."""
    arr = np.frombuffer(data, np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("Berkas tidak bisa dibaca sebagai citra. Gunakan JPG, JPEG, atau PNG.")
    color = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    colorful = False
    if color is not None:
        spread = np.abs(color[..., 0].astype(int) - color[..., 2].astype(int)).mean()
        colorful = bool(spread > 10)
    h, w = gray.shape[:2]
    small = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    info = dict(width=int(w), height=int(h), colorful=colorful, tiny=min(h, w) < 200)
    return small, info


_LOAD_LOCK = threading.Lock()
_WARM: dict = {"started": False, "ready": False, "error": None}


def load_embedder(key: str):
    """Muat model (sekali). Kunci mencegah dua pemanggil memuat/mengunduh model yang sama bersamaan."""
    with _LOAD_LOCK:
        return _load_embedder(key)


def warmup(index) -> None:
    """Siapkan model di latar belakang begitu aplikasi dibuka, supaya pencarian pertama tidak menunggu."""
    if index is None or index.key == "S0" or _WARM["started"]:
        return
    _WARM["started"] = True

    def _run():
        try:
            load_embedder(index.key)(np.zeros((IMG_SIZE, IMG_SIZE), np.uint8))
            _WARM["ready"] = True
        except Exception as e:  # ditampilkan saat pencarian
            _WARM["error"] = str(e)

    threading.Thread(target=_run, daemon=True).start()


def warm_state(index) -> str:
    """'na' (tanpa model), 'loading', 'ready', atau 'error'."""
    if index is None or index.key == "S0":
        return "na"
    if _WARM["ready"]:
        return "ready"
    return "error" if _WARM["error"] else "loading"


@lru_cache(maxsize=2)
def _load_embedder(key: str):
    import torch
    import torch.nn as nn

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if key == "S1":
        from torchvision.models import DenseNet201_Weights, densenet201

        model = densenet201(weights=DenseNet201_Weights.IMAGENET1K_V1)
        model.classifier = nn.Identity()
        model = model.eval().to(device)
        forward, mean, std = (lambda x: model(x)), IMNET_MEAN, IMNET_STD
    elif key == "S2":
        from transformers import AutoModel

        dino = AutoModel.from_pretrained(DINO_ID).eval().to(device)
        forward, mean, std = (lambda x: dino(pixel_values=x).pooler_output), IMNET_MEAN, IMNET_STD
    elif key == "S3":
        import open_clip

        bclip, pre = open_clip.create_model_from_pretrained(BIOMEDCLIP_ID)
        bclip = bclip.eval().to(device)
        norm = next(t for t in pre.transforms if t.__class__.__name__ == "Normalize")
        mean, std = tuple(float(v) for v in norm.mean), tuple(float(v) for v in norm.std)
        forward = lambda x: bclip.encode_image(x)  # noqa: E731
    else:
        raise ValueError(f"Skenario {key} tidak memakai model deep learning.")

    mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device).view(1, 3, 1, 1)

    def run(gray224: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            xb = torch.from_numpy(gray224[None]).to(device).float().div_(255.0).unsqueeze(1).repeat(1, 3, 1, 1)
            xb = (xb - mean_t) / std_t
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
                f = forward(xb)
        return l2norm(f.float().cpu().numpy())

    return run


def embed_query(gray224: np.ndarray, index: Index) -> np.ndarray:
    if index.key == "S0":
        ps = int(index.cfg.get("cfg", {}).get("PIXEL_SIZE", DEFAULT_PIXEL_SIZE))
        f = cv2.resize(gray224, (ps, ps), interpolation=cv2.INTER_AREA).ravel().astype("float32")
        return l2norm((f - f.mean())[None])
    return load_embedder(index.key)(gray224)


def search(q: np.ndarray, index: Index, k: int):
    """Top-K citra database paling mirip (cosine similarity). Mengembalikan (id, skor)."""
    sims = index.emb @ q[0]
    k = max(1, min(int(k), len(sims)))
    top = np.argpartition(-sims, k - 1)[:k]
    top = top[np.argsort(-sims[top])]
    return top, sims[top]


# --------------------------------------------------------------------------- gambar database
@lru_cache(maxsize=1)
def _image_lookup() -> dict:
    found = {}
    if IMAGES_DIR.exists():
        for p in IMAGES_DIR.rglob("*"):
            if p.suffix.lower() in IMG_EXT and not p.name.startswith("._") and "__MACOSX" not in p.parts:
                found[(p.parent.name.upper(), p.name.lower())] = p
    return found


def get_db_image(index: Index, i: int) -> Image.Image | None:
    """Ambil gambar database ke-i: dari thumbnail, path asli, atau folder dataset. None bila tidak ada."""
    thumb = THUMB_DIR / f"{i}.jpg"
    if thumb.exists():
        return Image.open(thumb).convert("L")
    raw = PurePosixPath(str(index.paths[i]).replace("\\", "/"))
    p = Path(str(raw))
    if not p.exists():
        p = _image_lookup().get((raw.parent.name.upper(), raw.name.lower()))
    if p is not None and Path(p).exists():
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if g is not None:
            return Image.fromarray(cv2.resize(g, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA))
    return None


def placeholder_image(text: str = "Gambar tidak tersedia") -> Image.Image:
    img = Image.new("L", (IMG_SIZE, IMG_SIZE), 28)
    d = ImageDraw.Draw(img)
    d.rectangle([8, 8, IMG_SIZE - 9, IMG_SIZE - 9], outline=70)
    w = d.textlength(text)
    d.text(((IMG_SIZE - w) / 2, IMG_SIZE / 2 - 5), text, fill=150)
    return img


def to_b64(img: Image.Image, quality: int = 85) -> str:
    import base64

    buf = io.BytesIO()
    img.convert("L").save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def basename(path: str) -> str:
    return PurePosixPath(str(path).replace("\\", "/")).name
