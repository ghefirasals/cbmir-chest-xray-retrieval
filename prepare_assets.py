"""
Buat gambar kecil (thumbnail) untuk hasil pencarian, dari dataset asli.

Pemakaian (sekali saja):
    python prepare_assets.py --dataset "C:\\path\\ke\\archive.zip"      # ZIP dibaca langsung, tanpa diekstrak
    python prepare_assets.py --dataset "C:\\path\\ke\\chest_xray"        # atau folder

Hasil: assets/thumbs/<nomor>.jpg (224x224, hitam putih), satu per baris di data/index_cbmir.npz.
Nomor mengikuti urutan baris index, jadi jangan ganti index setelah thumbnail dibuat.
"""
import argparse
import zipfile
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

IMG_EXT = {".jpeg", ".jpg", ".png"}


def key_of(path_like: str):
    p = PurePosixPath(str(path_like).replace("\\", "/"))
    return p.parent.name.upper(), p.name.lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="file ZIP atau folder chest_xray")
    ap.add_argument("--index", default="data/index_cbmir.npz")
    ap.add_argument("--out", default="assets/thumbs")
    ap.add_argument("--size", type=int, default=224)
    a = ap.parse_args()

    paths = [str(x) for x in np.load(a.index, allow_pickle=True)["paths"]]
    src = Path(a.dataset)
    zf, lookup = None, {}
    if src.is_file() and src.suffix.lower() == ".zip":
        zf = zipfile.ZipFile(src)
        for name in zf.namelist():
            p = PurePosixPath(name)
            if p.suffix.lower() in IMG_EXT and "__MACOSX" not in p.parts and not p.name.startswith("._"):
                lookup.setdefault(key_of(name), name)
    else:
        for p in src.rglob("*"):
            if p.suffix.lower() in IMG_EXT and "__MACOSX" not in p.parts and not p.name.startswith("._"):
                lookup.setdefault(key_of(p.as_posix()), p)
    print(f"Citra pada dataset: {len(lookup)}")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    miss = 0
    for i, raw in enumerate(paths):
        ref = lookup.get(key_of(raw))
        g = None
        if ref is not None:
            if zf is not None:
                g = cv2.imdecode(np.frombuffer(zf.read(ref), np.uint8), cv2.IMREAD_GRAYSCALE)
            else:
                g = cv2.imread(str(ref), cv2.IMREAD_GRAYSCALE)
        if g is None:
            miss += 1
            continue
        g = cv2.resize(g, (a.size, a.size), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / f"{i}.jpg"), g, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(paths)}")
    print(f"Selesai: {len(paths) - miss} thumbnail dibuat, {miss} tidak ditemukan. Folder: {out}")
    if miss:
        print("Sebagian gambar tidak ditemukan: pastikan dataset sama dengan yang dipakai di Code Ocean.")


if __name__ == "__main__":
    main()
