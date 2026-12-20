# RontgenMirip: aplikasi CBMIR rontgen dada (Streamlit)

Aplikasi pencarian citra rontgen dada yang paling mirip, berdasarkan notebook `CBMIR_CodeOcean.ipynb`
(DenseNet201 / DINOv2 / BiomedCLIP + cosine similarity). Untuk tujuan akademik, bukan alat diagnosis.

## 1. Buat index pencarian (sekali saja)
Dari folder `cbmir_app`, jalankan salah satu (dataset berupa folder `chest_xray` atau file ZIP-nya):
```bash
python build_index.py --dataset "C:\\path\\ke\\chest_xray"
python build_index.py --dataset "C:\\path\\ke\\archive.zip"
```
Skrip mengikuti notebook (deduplikasi, pembagian per pasien, grayscale 224x224, BiomedCLIP, L2-normalize) lalu membuat
`data/index_cbmir.npz`, `data/run_config.json`, dan thumbnail di `assets/thumbs/`. Pada CPU sekitar 5 sampai 10 menit;
unduhan pertama BiomedCLIP sekitar 800 MB.

Alternatif: bila `index_cbmir.npz` dan `run_config.json` dari `/results` Code Ocean sudah ada, salin ke `data/`,
lalu buat gambar hasil pencarian (sekali saja, ZIP dibaca langsung) dengan `python prepare_assets.py --dataset "C:\\path\\ke\\archive.zip"`.

Model yang dipakai aplikasi ditentukan dari dimensi embedding pada index (1024 = baseline piksel, 1920 = DenseNet201,
768 = DINOv2, 512 = BiomedCLIP), sehingga selalu sama dengan model pembuat index.

## 2. Jalankan
Cara tercepat di Windows: klik dua kali `jalankan.bat` (pasang pustaka, buat index bila belum ada, lalu buka aplikasi).
Manual:
```bash
pip install -r requirements.txt
streamlit run app.py
```
Pencarian pertama mengunduh bobot model (BiomedCLIP ± 800 MB, DINOv2 ± 350 MB, DenseNet201 ± 80 MB), lalu tersimpan di cache.
Untuk deploy lebih ringan, hapus pustaka yang tidak dipakai model terpilih dari `requirements.txt`.

## Struktur
```
app.py              tampilan (5 halaman: Beranda, Cari rontgen, Riwayat, Panduan, Tentang)
core.py             logika pencarian, identik dengan notebook
build_index.py      pembuat index + thumbnail dari dataset
prepare_assets.py   pembuat thumbnail saja
data/  assets/      berkas index dan gambar
.streamlit/config.toml
```
Coba Aplikasinya: https://cbmir-chest-xray-retrieval-358-372-387.streamlit.app/
