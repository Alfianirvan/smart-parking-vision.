import cv2
import numpy as np

KONFIG_BAWAAN = {
    "ambang": 0.42,
    "clahe_clip": 3.0,
    "clahe_tile": 8.0,
    "d0": 60.0,
    "kernel_open": 3.0,
    "kernel_close": 9.0,
    "margin": 0.08,
    "yolo_conf": 0.25,
    "ambang_yolo": 0.20,
}


def titik_zona(z, w_ref=1.0, h_ref=1.0):
    """
    Kembalikan 4 titik sudut [TL, TR, BR, BL] dalam koordinat normalisasi (0..1).
    w_ref, h_ref = ukuran FOTO ACUAN saat grid digambar (grid["lebar"], grid["tinggi"]),
    BUKAN ukuran foto yang sedang diolah. Kalau dibagi ukuran foto baru, zona akan
    bergeser atau keluar dari gambar saat ukuran foto berbeda.
    """
    if isinstance(z.get("titik"), list) and len(z["titik"]) == 4:
        pts = [(float(p[0]), float(p[1])) for p in z["titik"]]
    else:
        x = float(z.get("x", 0))
        y = float(z.get("y", 0))
        w = float(z.get("w", 0))
        h = float(z.get("h", 0))
        pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]

    if any(px > 1.5 or py > 1.5 for px, py in pts):
        pts = [(px / max(1.0, w_ref), py / max(1.0, h_ref)) for px, py in pts]
    return pts


def skala_grid(g, w, h):
    """Ubah zona ke piksel foto yang sedang diolah (w x h), berapa pun ukurannya."""
    w_ref = float(g.get("lebar") or w)
    h_ref = float(g.get("tinggi") or h)
    zona_baru = []
    for z in g.get("zona", []):
        pts = [(px * w, py * h) for px, py in titik_zona(z, w_ref, h_ref)]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        zona_baru.append({
            **z,
            "pts": pts,
            "x": min(xs),
            "y": min(ys),
            "w": max(xs) - min(xs),
            "h": max(ys) - min(ys),
        })
    return {"zona": zona_baru}


def bilinear(pts, u, v):
    tl, tr, br, bl = pts
    x = (1 - u) * (1 - v) * tl[0] + u * (1 - v) * tr[0] + u * v * br[0] + (1 - u) * v * bl[0]
    y = (1 - u) * (1 - v) * tl[1] + u * (1 - v) * tr[1] + u * v * br[1] + (1 - u) * v * bl[1]
    return (float(x), float(y))


def daftar_sel(g):
    hasil = []
    for z in g.get("zona", []):
        baris = max(1, int(z.get("baris", 1)))
        kolom = max(1, int(z.get("kolom", 1)))
        pts = z.get("pts") or titik_zona(z)
        for r in range(baris):
            for c in range(kolom):
                u0, u1 = c / kolom, (c + 1) / kolom
                v0, v1 = r / baris, (r + 1) / baris
                poli = [
                    bilinear(pts, u0, v0),
                    bilinear(pts, u1, v0),
                    bilinear(pts, u1, v1),
                    bilinear(pts, u0, v1),
                ]
                xs = [p[0] for p in poli]
                ys = [p[1] for p in poli]
                hasil.append({
                    "zona": z.get("nama", "?"),
                    "baris": r,
                    "kolom": c,
                    "poli": poli,
                    "x": min(xs),
                    "y": min(ys),
                    "w": max(xs) - min(xs),
                    "h": max(ys) - min(ys),
                })
    return hasil


def gaussian_lowpass(gray, d0):
    """Gaussian low-pass filter di domain frekuensi menggunakan cutoff D0."""
    rows, cols = gray.shape
    crow, ccol = rows // 2, cols // 2
    u = np.arange(rows).reshape(-1, 1) - crow
    v = np.arange(cols).reshape(1, -1) - ccol
    d2 = u * u + v * v
    d0_safe = max(5.0, float(d0))
    h_mask = np.exp(-d2 / (2.0 * (d0_safe ** 2)))

    f = np.fft.fft2(gray.astype(np.float32))
    fshift = np.fft.fftshift(f)
    img_back = np.fft.ifft2(np.fft.ifftshift(fshift * h_mask))
    return np.uint8(np.clip(np.abs(img_back), 0, 255))


def olah(img, g, k):
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. CLAHE (Equalization lokal)
    clip = float(k.get("clahe_clip", 3.0))
    tile = max(2, int(round(float(k.get("clahe_tile", 8.0)))))
    clahe_obj = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    clahe_img = clahe_obj.apply(gray)

    # 2. Gaussian low-pass filter (memakai parameter d0 dari web)
    d0 = float(k.get("d0", 60.0))
    blur = gaussian_lowpass(clahe_img, d0)

    # 3. Deteksi tepi Sobel + Otsu
    gx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.uint8(np.clip(cv2.magnitude(gx, gy), 0, 255))
    _, sobel_img = cv2.threshold(mag, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 4. Operasi morfologi (Closing dulu menyatukan bodi motor, baru Opening buang bintik)
    k_open = max(1, int(round(float(k.get("kernel_open", 3.0)))))
    k_close = max(1, int(round(float(k.get("kernel_close", 9.0)))))
    if k_open % 2 == 0:
        k_open += 1
    if k_close % 2 == 0:
        k_close += 1
    morf = cv2.morphologyEx(sobel_img, cv2.MORPH_CLOSE, np.ones((k_close, k_close), np.uint8))
    morf = cv2.morphologyEx(morf, cv2.MORPH_OPEN, np.ones((k_open, k_open), np.uint8))

    gs = skala_grid(g, w, h)
    semua_sel = daftar_sel(gs)
    ambang = float(k.get("ambang", 0.42))
    margin = min(0.3, max(0.0, float(k.get("margin", 0.08))))

    for s in semua_sel:
        mask = np.zeros((h, w), dtype=np.uint8)
        poli = s["poli"]
        if margin > 0:
            cx = sum(p[0] for p in poli) / 4.0
            cy = sum(p[1] for p in poli) / 4.0
            poli = [(cx + (px - cx) * (1.0 - 2 * margin), cy + (py - cy) * (1.0 - 2 * margin)) for px, py in poli]

        poly_np = np.array([[int(round(px)), int(round(py))] for px, py in poli], dtype=np.int32)
        cv2.fillPoly(mask, [poly_np], 255)
        area = cv2.countNonZero(mask)
        if area > 0:
            tepi_sel = cv2.bitwise_and(morf, morf, mask=mask)
            rasio = cv2.countNonZero(tepi_sel) / float(area)
        else:
            rasio = 0.0
        s["rasio"] = round(rasio, 4)
        s["terisi"] = bool(rasio >= ambang)

    ringkas_zona = []
    for z in gs["zona"]:
        nama = z.get("nama", "?")
        sel_z = [s for s in semua_sel if s["zona"] == nama]
        total = len(sel_z)
        terisi = sum(1 for s in sel_z if s["terisi"])
        persen = round(terisi / total * 100) if total else 0
        ringkas_zona.append({
            "nama": nama,
            "terisi": terisi,
            "total": total,
            "persen": persen,
            "sisa": max(0, total - terisi),
        })

    return {
        "zona": ringkas_zona,
        "sel": semua_sel,
        "tahap": {
            "gray": gray,
            "clahe": clahe_img,
            "gauss": blur,
            "gaussian": blur,
            "sobel": sobel_img,
            "morf": morf,
            "morfologi": morf,
        },
    }


def gambar_hasil(img, r):
    out = img.copy()
    overlay = out.copy()
    for s in r.get("sel", []):
        poly_np = np.array([[int(round(px)), int(round(py))] for px, py in s["poli"]], dtype=np.int32)
        warna = (40, 40, 220) if s["terisi"] else (40, 180, 60)
        cv2.fillPoly(overlay, [poly_np], warna)
        cv2.polylines(out, [poly_np], True, warna, 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.32, out, 0.68, 0, out)
    return out


def metrik_ambang(rasio, benar, ambang, grid_ambang):
    pred = [1 if x >= ambang else 0 for x in rasio]
    tp = sum(1 for p, b in zip(pred, benar) if p == 1 and b == 1)
    tn = sum(1 for p, b in zip(pred, benar) if p == 0 and b == 0)
    fp = sum(1 for p, b in zip(pred, benar) if p == 1 and b == 0)
    fn = sum(1 for p, b in zip(pred, benar) if p == 0 and b == 1)
    total = len(benar) or 1
    akurasi = round((tp + tn) / total * 100, 1)
    return {"akurasi": akurasi, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def evaluasi(data, k):
    rasio, benar = [], []
    ambang = float(k.get("ambang", 0.42))
    for img, g, label in data:
        r = olah(img, g, k)
        rasio += [s["rasio"] for s in r["sel"]]
        benar += [int(y) for y in label]
    return {"P4": metrik_ambang(rasio, benar, ambang, [])}