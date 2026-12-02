"""
Pipeline pengolahan citra Smart Parking Vision (versi zona poligon).

Setiap zona parkir digambar sebagai poligon (3-12 titik, koordinat 0..1) dan
diberi kapasitas (jumlah motor saat penuh). Keterisian zona dihitung dari
persentase luas poligon yang tertutup objek, lalu diubah menjadi perkiraan
jumlah motor:  perkiraan = kapasitas x min(1, fraksi / f_penuh).

Skenario uji
  P0  grayscale -> Sobel + Otsu
  P1  P0 + CLAHE                      (Bab 3)
  P2  P1 + Gaussian low-pass FFT      (Bab 4)
  P3  P0 + opening/closing            (Bab 9)
  P4  CLAHE + Gaussian + Sobel + morfologi (pipeline lengkap)
  P6  pengurangan latar (foto kosong acuan) + morfologi (Jobsheet Arithmetic)
"""
import cv2
import numpy as np

SKENARIO = ["P0", "P1", "P2", "P3", "P4", "P6"]
NAMA_SKENARIO = {
    "P0": "Gray + Sobel",
    "P1": "+ CLAHE",
    "P2": "+ CLAHE + Gaussian",
    "P3": "Gray + Sobel + morfologi",
    "P4": "Pipeline lengkap",
    "P6": "Pengurangan latar",
}

KONFIG_BAWAAN = {
    "clahe_clip": 3.0,
    "clahe_tile": 8,
    "gaussian_d0": 60.0,
    "kernel_opening": 3,
    "kernel_closing": 15,
    "ambang_latar": 0,        # 0 = otomatis (Otsu)
    "f_penuh": {s: 0.55 for s in SKENARIO},
    "skenario_utama": "P4",
    "yolo_conf": 0.25,
    "ambang_kolom": 0.25,     # metode celah: kolom dianggap kosong bila terisi < 25%
    "batas_penuh": 90,
    "batas_hampir": 70,
}

# kunci lama di data/konfig.json -> kunci baru
ALIAS_KONFIG = {"d0": "gaussian_d0", "kernel_open": "kernel_opening", "kernel_close": "kernel_closing"}


def gabung_konfig(k):
    out = {**KONFIG_BAWAAN, "f_penuh": dict(KONFIG_BAWAAN["f_penuh"])}
    for a, b in (k or {}).items():
        a = ALIAS_KONFIG.get(a, a)
        if a == "f_penuh" and isinstance(b, dict):
            out["f_penuh"].update({s: float(v) for s, v in b.items() if s in SKENARIO})
        elif a in out or a == "_abaikan":
            out[a] = b
    return out


# ---------------------------------------------------------------- zona
def rapikan_zona(daftar):
    """Validasi daftar zona dari web. Titik dinormalisasi 0..1."""
    hasil, nama_ada = [], set()
    for z in daftar or []:
        nama = str(z.get("nama", "")).strip()[:20]
        titik = z.get("titik") or []
        if not nama or nama in nama_ada or not (3 <= len(titik) <= 12):
            continue
        pts = [[min(1.0, max(0.0, float(p[0]))), min(1.0, max(0.0, float(p[1])))] for p in titik]
        kap = max(1, min(500, int(z.get("kapasitas") or 1)))
        nama_ada.add(nama)
        item = {"nama": nama, "kapasitas": kap, "titik": pts,
                "metode": "celah" if z.get("metode") == "celah" else "area",
                "arah": "v" if z.get("arah") == "v" else "h"}
        fz = z.get("f_penuh")
        if isinstance(fz, dict):
            fz = {s: round(min(1.0, max(0.02, float(v))), 3) for s, v in fz.items() if s in SKENARIO and v not in (None, "")}
            if fz:
                item["f_penuh"] = fz
        hasil.append(item)
    return hasil


def dari_grid_lama(g):
    """Ubah grid.json lama (kotak/4 titik + baris x kolom) menjadi zona poligon."""
    w = float(g.get("lebar") or 1)
    h = float(g.get("tinggi") or 1)
    out = []
    for z in g.get("zona", []):
        if isinstance(z.get("titik"), list) and len(z["titik"]) >= 3:
            pts = [[float(p[0]), float(p[1])] for p in z["titik"]]
        else:
            x, y, ww, hh = (float(z.get(k, 0)) for k in ("x", "y", "w", "h"))
            pts = [[x, y], [x + ww, y], [x + ww, y + hh], [x, y + hh]]
        if any(p[0] > 1.5 or p[1] > 1.5 for p in pts):
            pts = [[p[0] / w, p[1] / h] for p in pts]
        kap = int(z.get("baris", 1)) * int(z.get("kolom", 1))
        out.append({"nama": str(z.get("nama", "?")), "kapasitas": max(1, kap), "titik": pts})
    return rapikan_zona(out)


def rapikan_abaikan(daftar):
    """Area abaikan: poligon tiang, pot, cone, dsb. yang tidak dihitung untuk zona mana pun."""
    out = []
    for a in daftar or []:
        t = a.get("titik") if isinstance(a, dict) else a
        if isinstance(t, list) and 3 <= len(t) <= 12:
            out.append({"titik": [[min(1.0, max(0.0, float(x))), min(1.0, max(0.0, float(y)))] for x, y in t]})
    return out[:30]


def poligon_px(z, w, h):
    return np.array([[p[0] * w, p[1] * h] for p in z["titik"]], dtype=np.int32)


def masker_zona(z, w, h, abaikan=None):
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [poligon_px(z, w, h)], 255)
    for a in abaikan or []:
        cv2.fillPoly(m, [poligon_px(a, w, h)], 0)
    return m


def profil_kolom(bw, m, arah="h"):
    """Keterisian tiap kolom zona (deretan horizontal) atau tiap baris (deretan vertikal)."""
    isi = (bw > 0) & (m > 0)
    ax = 0 if arah == "h" else 1
    luas = np.count_nonzero(m, axis=ax)
    terisi = np.count_nonzero(isi, axis=ax)
    sah = luas >= 3
    return (terisi[sah] / luas[sah]).astype(np.float32)


def sisa_celah(prof, kap, ambang):
    """
    Metode celah: jumlahkan lebar bagian kosong di sepanjang deretan lalu bagi lebar satu slot.
    Sama seperti 'kalau motor dirapatkan, masih muat berapa motor lagi'.
    Celah sempit (< 35% slot) di antara dua motor tidak dihitung.
    """
    if prof is None or not len(prof) or kap < 1:
        return 0
    slot = len(prof) / kap
    kosong = prof < ambang
    total, run = 0, 0
    for k_ in list(kosong) + [False]:
        if k_:
            run += 1
        else:
            if run >= 0.35 * slot:
                total += run
            run = 0
    return int(min(kap, np.floor(total / slot + 0.25)))


def titik_dalam(z, x, y, w, h):
    return cv2.pointPolygonTest(poligon_px(z, w, h).astype(np.float32), (float(x), float(y)), False) >= 0


# ---------------------------------------------------------------- operasi citra
def gaussian_lowpass(gray, d0):
    """Gaussian low-pass di domain frekuensi (FFT), Bab 4."""
    f = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
    r, c = gray.shape
    u = np.arange(r) - r / 2
    v = np.arange(c) - c / 2
    V, U = np.meshgrid(v, u)
    H = np.exp(-(U ** 2 + V ** 2) / (2 * float(d0) ** 2))
    out = np.real(np.fft.ifft2(np.fft.ifftshift(f * H)))
    return np.clip(out, 0, 255).astype(np.uint8)


def sobel_otsu(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.normalize(cv2.magnitude(gx, gy), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, bw = cv2.threshold(mag, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mag, bw


def morfologi(bw, k):
    ko = max(1, int(k["kernel_opening"]))
    kc = max(1, int(k["kernel_closing"]))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko)))
    return cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))


def siapkan(img, k, ref=None):
    """Hitung citra antara sekali, dipakai bersama oleh semua skenario."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    tile = max(1, int(k["clahe_tile"]))
    clahe = cv2.createCLAHE(clipLimit=float(k["clahe_clip"]), tileGridSize=(tile, tile)).apply(gray)
    gauss = gaussian_lowpass(clahe, k["gaussian_d0"])
    t = {"gray": gray, "clahe": clahe, "gauss": gauss}
    if ref is not None:
        rg = cv2.cvtColor(cv2.resize(ref, (img.shape[1], img.shape[0])), cv2.COLOR_BGR2GRAY)
        a = gaussian_lowpass(gray, k["gaussian_d0"])
        b = gaussian_lowpass(rg, k["gaussian_d0"])
        t["selisih"] = cv2.absdiff(a, b)
    return t


def masker_skenario(t, s, k):
    if s == "P0":
        return sobel_otsu(t["gray"])[1]
    if s == "P1":
        return sobel_otsu(t["clahe"])[1]
    if s == "P2":
        return sobel_otsu(t["gauss"])[1]
    if s == "P3":
        return morfologi(sobel_otsu(t["gray"])[1], k)
    if s == "P4":
        return morfologi(sobel_otsu(t["gauss"])[1], k)
    if s == "P6":
        if "selisih" not in t:
            return None
        amb = int(k.get("ambang_latar") or 0)
        if amb > 0:
            _, bw = cv2.threshold(t["selisih"], amb, 255, cv2.THRESH_BINARY)
        else:
            _, bw = cv2.threshold(t["selisih"], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return morfologi(bw, k)
    raise ValueError(s)


def status_dari_persen(p, k):
    if p >= k["batas_penuh"]:
        return "penuh"
    if p >= k["batas_hampir"]:
        return "hampir"
    return "tersedia"


def f_zona(z, s, f_global):
    """f_penuh khusus zona (bila sudah dikalibrasi) atau nilai global skenario."""
    return float((z.get("f_penuh") or {}).get(s) or f_global)


def hitung_zona(bw, zona, k, f_penuh, s=None, profil=False):
    h, w = bw.shape
    out = []
    for z in zona:
        m = masker_zona(z, w, h, k.get("_abaikan"))
        luas = int(np.count_nonzero(m))
        fr = float(np.count_nonzero(bw[m > 0])) / luas if luas else 0.0
        kap = z["kapasitas"]
        prof = profil_kolom(bw, m, z.get("arah", "h"))
        if z.get("metode") == "celah":
            sisa = sisa_celah(prof, kap, float(k.get("ambang_kolom", 0.25)))
            perk = kap - sisa
        else:
            perk = int(round(kap * min(1.0, fr / max(1e-3, f_zona(z, s, f_penuh) if s else f_penuh))))
        r = {"nama": z["nama"], "kapasitas": kap, "fraksi": round(fr, 4), "perkiraan": perk,
             "metode": z.get("metode", "area")}
        if profil:
            r["profil"] = prof
        out.append(r)
    return out


def lengkapi(z, k):
    z["sisa"] = max(0, z["kapasitas"] - z["perkiraan"])
    z["persen"] = round(100 * z["perkiraan"] / z["kapasitas"]) if z["kapasitas"] else 0
    z["status"] = status_dari_persen(z["persen"], k)
    return z


def olah(img, zona, k, ref=None, skenario=None):
    """Proses satu foto. Kembalikan tahap (citra antara), masker utama, dan hasil per zona."""
    k = gabung_konfig(k)
    s = skenario or k["skenario_utama"]
    if s == "P6" and ref is None:
        s = "P4"
    t = siapkan(img, k, ref)
    mag, bw_sobel = sobel_otsu(t["gauss"])
    morf = morfologi(bw_sobel, k)
    bw = masker_skenario(t, s, k)
    tahap = {"gray": t["gray"], "clahe": t["clahe"], "gauss": t["gauss"], "sobel": bw_sobel, "morf": morf}
    if "selisih" in t:
        tahap["latar"] = masker_skenario(t, "P6", k)
    hasil = [lengkapi(z, k) for z in hitung_zona(bw, zona, k, k["f_penuh"].get(s, 0.55), s)]
    return {"skenario": s, "tahap": tahap, "masker": bw, "zona": hasil}


def semua_skenario(img, zona, k, ref=None):
    """Fraksi area per zona untuk setiap skenario (dipakai evaluasi)."""
    k = gabung_konfig(k)
    t = siapkan(img, k, ref)
    out = {}
    for s in SKENARIO:
        bw = masker_skenario(t, s, k)
        if bw is not None:
            out[s] = {z["nama"]: (z["fraksi"], z["profil"]) for z in hitung_zona(bw, zona, k, 1.0, profil=True)}
    return out


# ---------------------------------------------------------------- gambar hasil
WARNA = {"tersedia": (94, 160, 34), "hampir": (11, 158, 245), "penuh": (68, 68, 239)}


def gambar_hasil(img, zona, hasil, masker=None, kotak=None, abaikan=None):
    out = img.copy()
    h, w = img.shape[:2]
    s = max(1.0, w / 800)
    if masker is not None:
        lap = out.copy()
        lap[masker > 0] = (0, 200, 255)
        semua = np.zeros((h, w), np.uint8)
        for z in zona:
            cv2.fillPoly(semua, [poligon_px(z, w, h)], 255)
        for a in abaikan or []:
            cv2.fillPoly(semua, [poligon_px(a, w, h)], 0)
        campur = cv2.addWeighted(out, 0.65, lap, 0.35, 0)
        out[semua > 0] = campur[semua > 0]
    for b in kotak or []:
        x, y, bw_, bh = (int(v) for v in b[:4])
        cv2.rectangle(out, (x, y), (x + bw_, y + bh), (255, 120, 40), max(1, int(2 * s)))
    for a in abaikan or []:
        cv2.polylines(out, [poligon_px(a, w, h)], True, (160, 160, 160), max(1, int(2 * s)), cv2.LINE_AA)
    peta = {r["nama"]: r for r in hasil}
    for z in zona:
        r = peta.get(z["nama"])
        if not r:
            continue
        pts = poligon_px(z, w, h)
        warna = WARNA[r["status"]]
        cv2.polylines(out, [pts], True, warna, max(2, int(3 * s)))
        teks = f'{z["nama"]}: {r["perkiraan"]}/{r["kapasitas"]}'
        x0, y0 = pts[:, 0].min(), max(int(18 * s), pts[:, 1].min())
        (tw, th), _ = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s, max(1, int(s)))
        cv2.rectangle(out, (x0, y0 - th - int(8 * s)), (x0 + tw + int(8 * s), y0), warna, -1)
        cv2.putText(out, teks, (x0 + int(4 * s), y0 - int(4 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55 * s, (255, 255, 255), max(1, int(s)), cv2.LINE_AA)
    return out


# ---------------------------------------------------------------- evaluasi
def _skor(prediksi, benar, kap, k):
    """prediksi/benar/kap: list sejajar per (foto, zona)."""
    if not benar:
        return None
    err = [abs(p - b) for p, b in zip(prediksi, benar)]
    st_p = [status_dari_persen(100 * p / c, k) for p, c in zip(prediksi, kap)]
    st_b = [status_dari_persen(100 * b / c, k) for b, c in zip(benar, kap)]
    total_b = sum(benar)
    return {
        "mae": round(sum(err) / len(err), 2),
        "akurasi_status": round(100 * sum(a == b for a, b in zip(st_p, st_b)) / len(st_b), 1),
        "galat_total_persen": round(100 * abs(sum(prediksi) - total_b) / total_b, 1) if total_b else None,
        "n": len(benar),
    }


def perkiraan_dari_fraksi(fr, kap, f):
    return int(round(kap * min(1.0, fr / max(1e-3, f))))


def kalibrasi_f(baris, s):
    """Cari f_penuh yang meminimalkan MAE pada data latih."""
    terbaik, mae_min = 0.55, None
    for f in np.arange(0.05, 1.001, 0.01):
        e = [abs(perkiraan_dari_fraksi(r["fraksi"][s], r["kap"], f) - r["benar"]) for r in baris]
        m = sum(e) / len(e)
        if mae_min is None or m < mae_min - 1e-9:
            terbaik, mae_min = round(float(f), 2), m
    return terbaik


def kalibrasi_ambang(baris, s):
    """Cari ambang kolom kosong (metode celah) yang meminimalkan MAE pada data latih."""
    terbaik, mae_min = 0.25, None
    for a in np.arange(0.05, 0.61, 0.01):
        e = [abs(b["kap"] - sisa_celah(b["profil"][s], b["kap"], a) - b["benar"]) for b in baris]
        m = sum(e) / len(e)
        if mae_min is None or m < mae_min - 1e-9:
            terbaik, mae_min = round(float(a), 2), m
    return terbaik


def evaluasi(data, zona, k, ref=None):
    """
    data: list {nama, img, jumlah:{zona:n}, uji:bool}
    f_penuh dikalibrasi pada foto latih (uji=False), skor dilaporkan pada foto uji.
    Bila semua foto belum ditandai, skor dihitung pada seluruh foto (dengan catatan).
    """
    k = gabung_konfig(k)
    kap = {z["nama"]: z["kapasitas"] for z in zona}
    baris = []
    for d in data:
        fr = semua_skenario(d["img"], zona, k, ref)
        for zn, n in d["jumlah"].items():
            if zn in kap and n is not None:
                baris.append({"foto": d["nama"], "zona": zn, "benar": int(n), "kap": kap[zn],
                              "uji": bool(d.get("uji")), "fraksi": {s: fr[s][zn][0] for s in fr},
                              "profil": {s: fr[s][zn][1] for s in fr}})
    latih = [b for b in baris if not b["uji"]]
    uji = [b for b in baris if b["uji"]]
    terpisah = bool(latih and uji)
    if not terpisah:
        latih = uji = baris
    for b in baris:
        b["dinilai"] = any(b is u for u in uji)
    metode_z = {z["nama"]: z.get("metode", "area") for z in zona}
    hasil = {}
    for s in SKENARIO:
        if not baris or s not in baris[0]["fraksi"]:
            hasil[s] = None
            continue
        f_kini = k["f_penuh"].get(s, 0.55)
        f_baru = kalibrasi_f(latih, s)
        # f per zona: kalibrasi dari baris zona itu saja (minimal 2 foto berisi motor), selain itu f global
        f_per_zona = {}
        for zn in kap:
            bz = [b for b in latih if b["zona"] == zn]
            if len([b for b in bz if b["benar"] > 0]) >= 2:
                f_per_zona[zn] = kalibrasi_f(bz, s)
        fz_kini = {z["nama"]: f_zona(z, s, f_kini) for z in zona}
        a_kini = float(k["ambang_kolom"])
        a_baru = kalibrasi_ambang(latih, s)

        def pred(b, f, amb, paksa=None):
            m = paksa or metode_z[b["zona"]]
            if m == "celah":
                return b["kap"] - sisa_celah(b["profil"][s], b["kap"], amb)
            return perkiraan_dari_fraksi(b["fraksi"][s], b["kap"], f)
        pk = [pred(b, fz_kini[b["zona"]], a_kini) for b in uji]
        pb = [pred(b, f_baru, a_baru) for b in uji]
        pz = [pred(b, f_per_zona.get(b["zona"], f_baru), a_baru) for b in uji]
        pa = [pred(b, f_per_zona.get(b["zona"], f_baru), a_baru, "area") for b in uji]
        pc = [pred(b, 1.0, a_baru, "celah") for b in uji]
        bn = [b["benar"] for b in uji]
        kp = [b["kap"] for b in uji]
        hasil[s] = {"nama": NAMA_SKENARIO[s], "f_kini": f_kini, "f_kalibrasi": f_baru, "f_zona": f_per_zona,
                    "ambang_kini": a_kini, "ambang_kalibrasi": a_baru,
                    "kini": _skor(pk, bn, kp, k), "kalibrasi": _skor(pb, bn, kp, k),
                    "kalibrasi_zona": _skor(pz, bn, kp, k),
                    "semua_area": _skor(pa, bn, kp, k), "semua_celah": _skor(pc, bn, kp, k)}
    for b in baris:
        b.pop("profil", None)
    return {"skenario": hasil, "terpisah": terpisah, "jumlah_latih": len(latih),
            "jumlah_uji": len(uji), "baris": baris}


def skor_hitungan(prediksi_per_baris, baris, k):
    """Skor untuk metode yang langsung menghitung motor (YOLO)."""
    k = gabung_konfig(k)
    uji = [b for b in baris if b.get("dinilai", True)]
    pk = [prediksi_per_baris[(b["foto"], b["zona"])] for b in uji]
    return _skor(pk, [b["benar"] for b in uji], [b["kap"] for b in uji], k)
