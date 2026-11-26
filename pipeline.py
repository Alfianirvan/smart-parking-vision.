"""
Pipeline pengolahan citra Smart Parking Vision.

Tahap (sesuai materi kuliah):
  1. Grayscale                      (Bab 2)
  2. Equalization lokal / CLAHE     (Bab 3)
  3. Gaussian low-pass, domain frekuensi dengan FFT NumPy (Bab 4)
  4. Deteksi tepi Sobel + threshold Otsu (Bab 10)
  5. Opening lalu closing           (Bab 9)
Setelah itu setiap sel grid virtual dinilai terisi/kosong dari rasio piksel tepi,
lalu dihitung kepadatan dan perkiraan sisa tempat per zona.
"""
import cv2
import numpy as np

KONFIG_BAWAAN = {
    "clahe_clip": 3.0,     # batas kontras CLAHE
    "clahe_tile": 8,       # ukuran grid CLAHE
    "d0": 60,              # cutoff Gaussian low-pass (piksel frekuensi)
    "kernel_open": 3,      # ukuran structuring element opening
    "kernel_close": 15,    # ukuran structuring element closing
    "ambang": 0.25,        # rasio piksel tepi minimal agar sel dianggap terisi
    "margin": 0.08,        # bagian tepi sel yang diabaikan (supaya tidak ikut sel tetangga)
    "yolo_conf": 0.25,     # P5: skor minimal kotak YOLO agar dihitung sebagai motor
    "ambang_yolo": 0.30,   # P5: sel terisi jika bagian sel yang tertutup kotak motor di atas nilai ini
}

# Skenario pengujian P0-P4 (tahap mana yang aktif)
SKENARIO = {
    "P0": {"clahe": False, "gauss": False, "morf": False},
    "P1": {"clahe": True,  "gauss": False, "morf": False},
    "P2": {"clahe": True,  "gauss": True,  "morf": False},
    "P3": {"clahe": False, "gauss": False, "morf": True},
    "P4": {"clahe": True,  "gauss": True,  "morf": True},
}


def gaussian_lowpass_fft(gray, d0):
    """Gaussian low-pass di domain frekuensi: padding, DFT, kalikan H, IDFT, potong."""
    m, n = gray.shape
    p, q = 2 * m, 2 * n
    pad = cv2.copyMakeBorder(gray, 0, p - m, 0, q - n, cv2.BORDER_REFLECT).astype(np.float32)
    F = np.fft.fftshift(np.fft.fft2(pad))
    u = np.arange(p) - p / 2
    v = np.arange(q) - q / 2
    V, U = np.meshgrid(v, u)
    H = np.exp(-(U ** 2 + V ** 2) / (2.0 * d0 ** 2))
    g = np.real(np.fft.ifft2(np.fft.ifftshift(F * H)))[:m, :n]
    return np.clip(g, 0, 255).astype(np.uint8)


def tepi_sobel(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag = np.clip(mag / (mag.max() + 1e-6) * 255 * 2.5, 0, 255).astype(np.uint8)
    _, biner = cv2.threshold(mag, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return biner


def daftar_sel(grid):
    """Pecah setiap zona menjadi sel (baris x kolom). Mengembalikan list dict."""
    sel = []
    for z in grid.get("zona", []):
        b, k = max(1, int(z["baris"])), max(1, int(z["kolom"]))
        cw, ch = z["w"] / k, z["h"] / b
        for r in range(b):
            for c in range(k):
                sel.append({"zona": z["nama"], "baris": r, "kolom": c,
                            "x": z["x"] + c * cw, "y": z["y"] + r * ch, "w": cw, "h": ch})
    return sel


def skala_grid(grid, lebar, tinggi):
    """Grid disimpan dalam koordinat foto acuan; sesuaikan bila ukuran foto berbeda."""
    gw, gh = grid.get("lebar", lebar), grid.get("tinggi", tinggi)
    if gw == lebar and gh == tinggi:
        return grid
    sx, sy = lebar / gw, tinggi / gh
    g2 = dict(grid)
    g2["zona"] = [dict(z, x=z["x"] * sx, y=z["y"] * sy, w=z["w"] * sx, h=z["h"] * sy) for z in grid.get("zona", [])]
    return g2


def olah(img, grid, cfg=None, aktif=None):
    """Jalankan pipeline. aktif = dict skenario (bawaan P4). Mengembalikan tahap, sel, zona."""
    cfg = {**KONFIG_BAWAAN, **(cfg or {})}
    aktif = aktif or SKENARIO["P4"]
    tinggi, lebar = img.shape[:2]
    grid = skala_grid(grid, lebar, tinggi)

    tahap = {}
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    tahap["gray"] = g
    if aktif["clahe"]:
        t = int(cfg["clahe_tile"])
        g = cv2.createCLAHE(clipLimit=float(cfg["clahe_clip"]), tileGridSize=(t, t)).apply(g)
    tahap["clahe"] = g
    if aktif["gauss"]:
        g = gaussian_lowpass_fft(g, float(cfg["d0"]))
    tahap["gauss"] = g
    e = tepi_sobel(g)
    tahap["sobel"] = e
    if aktif["morf"]:
        ko, kc = int(cfg["kernel_open"]), int(cfg["kernel_close"])
        e = cv2.morphologyEx(e, cv2.MORPH_OPEN, np.ones((ko, ko), np.uint8))
        e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((kc, kc), np.uint8))
    tahap["morf"] = e

    sel = daftar_sel(grid)
    mg = float(cfg["margin"])
    for s in sel:
        x0 = int(s["x"] + s["w"] * mg); x1 = int(s["x"] + s["w"] * (1 - mg))
        y0 = int(s["y"] + s["h"] * mg); y1 = int(s["y"] + s["h"] * (1 - mg))
        roi = e[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
        rasio = float((roi > 0).mean()) if roi.size else 0.0
        s["rasio"] = round(rasio, 4)
        s["terisi"] = rasio > float(cfg["ambang"])

    zona = []
    for z in grid.get("zona", []):
        ss = [s for s in sel if s["zona"] == z["nama"]]
        isi = sum(1 for s in ss if s["terisi"])
        tot = len(ss)
        zona.append({"nama": z["nama"], "terisi": isi, "total": tot, "sisa": tot - isi,
                     "persen": round(isi / tot * 100) if tot else 0})
    return {"tahap": tahap, "sel": sel, "zona": zona, "lebar": lebar, "tinggi": tinggi}


def gambar_hasil(img, hasil):
    """Foto dengan sel hijau (kosong) / merah (terisi) dan label tiap zona."""
    out = img.copy()
    lapis = out.copy()
    for s in hasil["sel"]:
        warna = (60, 60, 220) if s["terisi"] else (70, 190, 70)
        p1 = (int(s["x"]) + 2, int(s["y"]) + 2)
        p2 = (int(s["x"] + s["w"]) - 2, int(s["y"] + s["h"]) - 2)
        cv2.rectangle(lapis, p1, p2, warna, -1)
    out = cv2.addWeighted(lapis, 0.28, out, 0.72, 0)
    for s in hasil["sel"]:
        warna = (60, 60, 220) if s["terisi"] else (70, 190, 70)
        cv2.rectangle(out, (int(s["x"]) + 2, int(s["y"]) + 2),
                      (int(s["x"] + s["w"]) - 2, int(s["y"] + s["h"]) - 2), warna, 1)
    pertama = {}
    for s in hasil["sel"]:
        pertama.setdefault(s["zona"], s)
    for z in hasil["zona"]:
        s = pertama.get(z["nama"])
        if not s:
            continue
        teks = f"Zona {z['nama']}  {z['persen']}%"
        (tw, th), _ = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        x, y = int(s["x"]), max(0, int(s["y"]) - th - 8)
        cv2.rectangle(out, (x, y), (x + tw + 8, y + th + 8), (20, 20, 20), -1)
        cv2.putText(out, teks, (x + 4, y + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def metrik_ambang(rasio, benar, ambang_kini, rentang=None):
    """
    Hitung akurasi/precision/recall pada ambang saat ini, lalu sapu ambang untuk
    mencari yang terbaik. Dipakai bersama oleh P0-P4 (rasio tepi) dan P5 (cakupan kotak YOLO).
    """
    rasio = np.asarray(rasio, dtype=float); benar = np.asarray(benar, dtype=int)

    def metrik(th):
        pred = (rasio > th).astype(int)
        tp = int(((pred == 1) & (benar == 1)).sum()); tn = int(((pred == 0) & (benar == 0)).sum())
        fp = int(((pred == 1) & (benar == 0)).sum()); fn = int(((pred == 0) & (benar == 1)).sum())
        n = len(benar) or 1
        return {"akurasi": round((tp + tn) / n * 100, 1),
                "precision": round(tp / (tp + fp) * 100, 1) if tp + fp else 0.0,
                "recall": round(tp / (tp + fn) * 100, 1) if tp + fn else 0.0,
                "tp": tp, "tn": tn, "fp": fp, "fn": fn}

    kini = metrik(float(ambang_kini))
    terbaik_th, terbaik = float(ambang_kini), kini
    for th in (rentang if rentang is not None else np.arange(0.01, 0.61, 0.01)):
        m = metrik(th)
        if m["akurasi"] > terbaik["akurasi"]:
            terbaik_th, terbaik = round(float(th), 2), m
    return {"jumlah_sel": int(len(benar)), "ambang_kini": kini,
            "ambang_terbaik": terbaik_th, "terbaik": terbaik}


def evaluasi(foto_label, cfg):
    """
    foto_label: list of (img, grid, label_list[0/1 per sel]).
    Mengembalikan metrik tiap skenario pada ambang saat ini dan ambang terbaik.
    """
    cfg = {**KONFIG_BAWAAN, **(cfg or {})}
    hasil = {}
    for kode, aktif in SKENARIO.items():
        rasio, benar = [], []
        for img, grid, label in foto_label:
            r = olah(img, grid, cfg, aktif)
            for s, y in zip(r["sel"], label):
                rasio.append(s["rasio"])
                benar.append(int(y))
        hasil[kode] = metrik_ambang(rasio, benar, cfg["ambang"])
    return hasil
