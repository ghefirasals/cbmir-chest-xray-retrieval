"""
Bangun index pencarian (index_cbmir.npz) langsung dari dataset, mengikuti notebook CBMIR_CodeOcean.

Pemakaian (cukup sekali):
    python build_index.py --dataset "C:\\path\\ke\\chest_xray"          # folder
    python build_index.py --dataset "C:\\path\\ke\\archive.zip"          # atau file ZIP

Hasil:
    data/index_cbmir.npz      embedding database (BiomedCLIP, 512 angka per citra) + label + path
    data/run_config.json      konfigurasi run
    assets/thumbs/<i>.jpg     gambar kecil tiap citra database, agar hasil pencarian bisa menampilkan gambar

Langkah yang sama dengan notebook: baca NORMAL/PNEUMONIA, buang __MACOSX dan ._*, deduplikasi
(label, nama file, ukuran), ID pasien dari nama file, StratifiedGroupKFold (7 lipatan, seed 42) agar
pasien tidak bercampur, grayscale 224x224 (INTER_AREA), lalu BiomedCLIP tanpa fine-tuning dan L2-normalize.
"""
import argparse
import json
import re
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CFG = dict(
    SEED=42, IMG_SIZE=224, BATCH=32, QUERY_FOLDS=7, PIXEL_SIZE=32,
    BIOMEDCLIP_ID="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
)
IMG_EXT = {".jpeg", ".jpg", ".png"}
LABELS = {"NORMAL": 0, "PNEUMONIA": 1}
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


def l2norm(a):
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)


def has_classes(root: Path) -> bool:
    return root.exists() and any((p.parent / "PNEUMONIA").is_dir() for p in root.rglob("NORMAL") if p.is_dir())


def resolve_dataset(arg: str, workdir: Path) -> Path:
    p = Path(arg)
    if p.is_file() and p.suffix.lower() == ".zip":
        target = workdir / "chest_xray_extracted"
        if not target.exists():
            print(f"Mengekstrak {p.name} ...")
            with zipfile.ZipFile(p) as zf:
                zf.extractall(target)
        p = target
    if not has_classes(p):
        raise SystemExit(f"Folder NORMAL/PNEUMONIA tidak ditemukan di: {arg}")
    return p


def get_patient_id(fname: str, label: str) -> str:
    if label == "PNEUMONIA":
        m = re.match(r"(person\d+)_", fname, re.I)
        if m:
            return "P_" + m.group(1).lower()
    else:
        m = re.search(r"IM-(\d+)", fname, re.I)
        if m:
            return "N_" + m.group(1)
    return "U_" + Path(fname).stem


def build_table(root: Path) -> pd.DataFrame:
    rows = []
    for p in root.rglob("*"):
        if p.suffix.lower() not in IMG_EXT or "__MACOSX" in p.parts or p.name.startswith("._"):
            continue
        label = p.parent.name.upper()
        if label not in LABELS:
            continue
        rows.append(dict(path=str(p), fname=p.name, label=label, y=LABELS[label],
                         patient_id=get_patient_id(p.name, label), size=p.stat().st_size))
    df = pd.DataFrame(rows)
    n_raw = len(df)
    df = df.sort_values("path").drop_duplicates(subset=["label", "fname", "size"]).reset_index(drop=True)
    print(f"File ditemukan: {n_raw} | setelah deduplikasi: {len(df)}")
    if len(df) == 0:
        raise SystemExit("Tidak ada citra ditemukan.")
    return df


def split_database(df: pd.DataFrame):
    from sklearn.model_selection import StratifiedGroupKFold

    sg = StratifiedGroupKFold(n_splits=CFG["QUERY_FOLDS"], shuffle=True, random_state=CFG["SEED"])
    db_idx, q_idx = next(sg.split(df, df.y.values, df.patient_id.values))
    assert not (set(df.patient_id.values[db_idx]) & set(df.patient_id.values[q_idx])), "Leakage pasien terdeteksi!"
    print(f"Database: {len(db_idx)} citra | Query (tidak dipakai aplikasi): {len(q_idx)} citra")
    return db_idx


def load_gray(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return cv2.resize(img, (CFG["IMG_SIZE"],) * 2, interpolation=cv2.INTER_AREA)


def load_all(paths) -> np.ndarray:
    with ThreadPoolExecutor(max_workers=8) as ex:
        return np.stack(list(ex.map(load_gray, paths))).astype(np.uint8)


def embed_biomedclip(X: np.ndarray) -> np.ndarray:
    import open_clip
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Memuat BiomedCLIP (unduhan pertama sekitar 800 MB) | device: {device}")
    model, pre = open_clip.create_model_from_pretrained(CFG["BIOMEDCLIP_ID"])
    model = model.eval().to(device)
    norm = next(t for t in pre.transforms if t.__class__.__name__ == "Normalize")
    mean = torch.tensor([float(v) for v in norm.mean], device=device).view(1, 3, 1, 1)
    std = torch.tensor([float(v) for v in norm.std], device=device).view(1, 3, 1, 1)

    out, t0, b = [], time.time(), CFG["BATCH"]
    with torch.no_grad():
        for i in range(0, len(X), b):
            xb = torch.from_numpy(X[i:i + b]).to(device).float().div_(255.0).unsqueeze(1).repeat(1, 3, 1, 1)
            xb = (xb - mean) / std
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
                f = model.encode_image(xb)
            out.append(f.float().cpu().numpy())
            done = min(i + b, len(X))
            if (i // b) % 10 == 0 or done == len(X):
                print(f"  {done}/{len(X)} citra | {time.time() - t0:.0f} detik")
    return l2norm(np.concatenate(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="folder chest_xray atau file ZIP-nya")
    ap.add_argument("--data-out", default="data")
    ap.add_argument("--thumbs-out", default="assets/thumbs")
    ap.add_argument("--batch", type=int, default=CFG["BATCH"])
    a = ap.parse_args()
    CFG["BATCH"] = a.batch

    with tempfile.TemporaryDirectory() as tmp:
        root = resolve_dataset(a.dataset, Path(tmp))
        df = build_table(root)
        db_idx = split_database(df)
        db = df.iloc[db_idx].reset_index(drop=True)

        t0 = time.time()
        X = load_all(db.path.tolist())
        print(f"Citra dimuat: {X.shape} | {time.time() - t0:.0f} detik")

        emb = embed_biomedclip(X)

        out = Path(a.data_out)
        out.mkdir(parents=True, exist_ok=True)
        # path asli (sementara) ikut disimpan; aplikasi memakai thumbnail, jadi folder dataset tidak wajib ada
        np.savez_compressed(out / "index_cbmir.npz", emb=emb, y=db.y.values, paths=np.asarray(db.path.tolist(), dtype=str))
        json.dump(dict(cfg=CFG, best="S3", scenario="BiomedCLIP", class_names=CLASS_NAMES),
                  open(out / "run_config.json", "w"), indent=2)

        th = Path(a.thumbs_out)
        th.mkdir(parents=True, exist_ok=True)
        for i in range(len(db)):
            cv2.imwrite(str(th / f"{i}.jpg"), X[i], [cv2.IMWRITE_JPEG_QUALITY, 88])

    print(f"\nSelesai. {len(db)} citra diindeks.\n  {out / 'index_cbmir.npz'}\n  {th} ({len(db)} thumbnail)\nSekarang jalankan: streamlit run app.py")


if __name__ == "__main__":
    main()
