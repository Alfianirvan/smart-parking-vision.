import cv2
import numpy as np

KONFIG_BAWAAN = {
    "ambang_tepi": 0.14,
    "ambang_warna": 0.18,
    "ambang_gabung": 0.25,
    "ambang_yolo": 0.20,
    "yolo_conf": 0.25,
    "margin": 0.10,
}


def titik_zona(z, w_img=1.0, h_img=1.0):
    """Kembalikan 4 titik sudut [TL, TR, BR, BL] dalam koordinat normalisasi (0..1)."""
    if isinstance(z.get("titik"), list) and len(z["titik"]) == 4:
        pts = [(float(p[0]), float(p[1])) for p in z["titik"]]
    else:
        x = float(z.get("x", 0))
        y = float(z.get("y", 0))
        w = float(z.get("w", 0))
        h = float(z.get("h", 0))
        pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]

    # Jika koordinat tersimpan dalam satuan piksel (> 1.5), ubah ke skala 0..1
    if any(px > 1.5 or py > 1.5 for px, py in pts):
        pts = [(px / max(1.0, w_img), py / max(1.0, h_img)) for px, py in pts]
    return pts


def skala_grid(g, w, h):
    zona_baru = []
    for z in g.get("zona", []):
        pts = [(px * w, py * h) for px, py in titik_zona(z, w, h)]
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
    """Interpolasi titik di dalam bidang miring 4 sudut (u, v dalam 0..1)."""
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


def olah(img, g, k):
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    gs = skala_grid(g, w, h)
    semua_sel = daftar_sel(gs)
    ambang = float(k.get("ambang_tepi", 0.14))

    for s in semua_sel:
        mask = np.zeros((h, w), dtype=np.uint8)
        poly_np = np.array([[int(round(px)), int(round(py))] for px, py in s["poli"]], dtype=np.int32)
        cv2.fillPoly(mask, [poly_np], 255)
        area = cv2.countNonZero(mask)
        if area > 0:
            tepi_sel = cv2.bitwise_and(edges, edges, mask=mask)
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
        "tahap": {"gray": gray, "edges": edges},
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
    for img, g, label in data:
        r = olah(img, g, k)
        rasio += [s["rasio"] for s in r["sel"]]
        benar += [int(y) for y in label]
    return {"P1": metrik_ambang(rasio, benar, k.get("ambang_tepi", 0.14), [])}