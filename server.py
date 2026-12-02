"""
Server Smart Parking Vision
- Menerima foto dari ESP32-CAM  : POST /upload
- Fitur Jeda/Stop Kamera       : POST /api/kamera/jeda
- Auto-resize foto uji besar   : mencegah HTTP 502 (Out of Memory) di Render Free
- Zona poligon + kapasitas      : data/zona.json
- Label jumlah motor per zona   : data/label.json  {foto: {"jumlah": {zona: n}, "uji": bool}}
- Foto latar kosong (P6)        : data/latar.jpg
- Metode utama                  : YOLO hasil latih sendiri bila ada, selain itu pipeline klasik
"""
import csv
import io
import json
import os
import random
import socket
import threading
import time
import zipfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory, abort, make_response
from functools import wraps

import pipeline
import yolo

BASE = Path(__file__).resolve().parent
DI_CLOUD = bool(os.environ.get("RENDER"))
CAPTURE_DIR = Path(os.environ.get("CAPTURE_DIR", "/tmp/capture" if DI_CLOUD else Path.home() / "capture"))
HASIL_DIR = BASE / "hasil"
DATA_DIR = BASE / "data"
GRID_FILE = DATA_DIR / "grid.json"          # format lama, hanya untuk migrasi
ZONA_FILE = DATA_DIR / "zona.json"
LATAR_FILE = DATA_DIR / "latar.jpg"
KONFIG_FILE = DATA_DIR / "konfig.json"
LABEL_FILE = DATA_DIR / "label.json"
KOTAK_FILE = DATA_DIR / "kotak.json"
MAKS_MODEL_BYTE = 80_000_000
LOG_FILE = DATA_DIR / "log_status.csv"
PORT = int(os.environ.get("PORT", 5000))
BATAS_ONLINE_DETIK = 90
MAKS_FOTO = int(os.environ.get("MAKS_FOTO", 400))
KUNCI_ADMIN = os.environ.get("KUNCI_ADMIN", "")

for d in (CAPTURE_DIR, HASIL_DIR, DATA_DIR):
    d.mkdir(parents=True, exist_ok=True)

LIVE_PENONTON_DETIK = 15
LIVE_MAKS_BYTE = 300_000

app = Flask(__name__, static_folder=str(BASE / "web"), static_url_path="")
kunci = threading.Lock()
terakhir = {"hasil": None, "kamera_ip": None, "kamera_jeda": False}
live = {"frame": None, "penonton": 0.0}


# ---------------- keamanan ----------------
def perlu_kunci(f):
    @wraps(f)
    def bungkus(*a, **kw):
        if KUNCI_ADMIN and request.headers.get("X-Api-Key", "") != KUNCI_ADMIN:
            return jsonify(ok=False, pesan="Kunci admin salah atau belum diisi"), 401
        return f(*a, **kw)
    return bungkus


# ---------------- util file ----------------
def baca_json(path, bawaan):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return bawaan


def tulis_json(path, isi):
    path.write_text(json.dumps(isi, indent=2, ensure_ascii=False), encoding="utf-8")


def konfig():
    k = pipeline.gabung_konfig(baca_json(KONFIG_FILE, {}))
    k["_abaikan"] = abaikan()
    return k


def simpan_konfig(k):
    tulis_json(KONFIG_FILE, {a: b for a, b in k.items() if not a.startswith("_")})


def abaikan():
    z = baca_json(ZONA_FILE, None)
    return pipeline.rapikan_abaikan(z.get("abaikan")) if isinstance(z, dict) else []


def zona():
    z = baca_json(ZONA_FILE, None)
    if isinstance(z, dict) and isinstance(z.get("zona"), list):
        return pipeline.rapikan_zona(z["zona"])
    if GRID_FILE.exists():                      # migrasi otomatis dari grid lama
        return pipeline.dari_grid_lama(baca_json(GRID_FILE, {}))
    return []


def latar():
    return cv2.imread(str(LATAR_FILE)) if LATAR_FILE.exists() else None


def label_semua():
    """Hanya label format baru (jumlah per zona). Label sel lama diabaikan."""
    return {n: v for n, v in baca_json(LABEL_FILE, {}).items() if isinstance(v, dict) and "jumlah" in v}


def metode_utama():
    return "yolo" if yolo.kustom() else "klasik"


def nama_baru():
    return datetime.now().strftime("parkir_%Y%m%d_%H%M%S_%f") + ".jpg"


def waktu_dari_nama(nama):
    try:
        return datetime.strptime(nama[7:22], "%Y%m%d_%H%M%S")
    except Exception:
        return datetime.fromtimestamp((CAPTURE_DIR / nama).stat().st_mtime)


def daftar_foto():
    return sorted([p.name for p in CAPTURE_DIR.glob("*.jpg")], reverse=True)


def bersihkan_foto_lama():
    lbl = label_semua()
    ktk = baca_json(KOTAK_FILE, {})
    for nama in daftar_foto()[MAKS_FOTO:]:
        if nama not in lbl and nama not in ktk:
            try:
                (CAPTURE_DIR / nama).unlink()
            except OSError:
                pass


# ---------------- proses ----------------
def hitung_foto(nama, img, zn, k, ref):
    """Hasil per zona memakai metode utama. Kembalikan (hasil_olah, metode, kotak)."""
    r = pipeline.olah(img, zn, k, ref)
    metode, kotak = metode_utama(), []
    if metode == "yolo":
        try:
            h, w = img.shape[:2]
            kotak = yolo.deteksi_cache(nama, img, float(k["yolo_conf"]))
            jml = yolo.hitung_per_zona(kotak, zn, w, h)
            for z in r["zona"]:
                z["perkiraan_klasik"] = z["perkiraan"]
                z["perkiraan"] = min(z["kapasitas"], jml.get(z["nama"], 0))
                pipeline.lengkapi(z, k)
        except Exception as e:
            print("YOLO gagal, kembali ke metode klasik:", e)
            metode = "klasik"
    return r, metode, kotak


def proses_foto(nama, catat=True):
    img = cv2.imread(str(CAPTURE_DIR / nama))
    if img is None:
        raise ValueError("Foto tidak bisa dibaca: " + nama)
    zn, k = zona(), konfig()
    r, metode, kotak = hitung_foto(nama, img, zn, k, latar())
    with kunci:
        for t in ("gray", "clahe", "gauss", "sobel", "morf", "latar"):
            p = HASIL_DIR / f"tahap_{t}.jpg"
            if t in r["tahap"]:
                cv2.imwrite(str(p), r["tahap"][t])
            elif p.exists():
                p.unlink()
        cv2.imwrite(str(HASIL_DIR / "hasil_terakhir.jpg"),
                    pipeline.gambar_hasil(img, zn, r["zona"], r["masker"] if metode == "klasik" else None, kotak,
                                         k.get("_abaikan")))
        waktu = waktu_dari_nama(nama)
        ringkas = {
            "file": nama,
            "waktu": waktu.isoformat(timespec="seconds"),
            "zona": r["zona"],
            "metode": metode,
            "skenario": r["skenario"] if metode == "klasik" else "YOLO",
            "jumlah_motor": sum(z["perkiraan"] for z in r["zona"]),
            "kapasitas": sum(z["kapasitas"] for z in r["zona"]),
            "zona_ada": bool(zn),
            "latar_ada": LATAR_FILE.exists(),
            "versi": time.time(),
        }
        terakhir["hasil"] = ringkas
        if catat and zn:
            baru = not LOG_FILE.exists()
            with LOG_FILE.open("a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if baru:
                    w.writerow(["waktu", "file", "zona", "terisi", "total", "persen", "sisa"])
                for z in r["zona"]:
                    w.writerow([ringkas["waktu"], nama, z["nama"], z["perkiraan"], z["kapasitas"], z["persen"], z["sisa"]])
    return ringkas


def proses_ulang_terakhir():
    foto = daftar_foto()
    if foto:
        proses_foto(foto[0], catat=False)


# ---------------- terima foto ----------------
@app.post("/upload")
@perlu_kunci
def upload():
    dari_web = (request.content_type or "").startswith("multipart/form-data")
    if dari_web:
        f = next(iter(request.files.values()), None)
        data = f.read() if f else b""
    else:
        # Jika kamera dijeda dari web, abaikan kiriman otomatis ESP32-CAM
        if terakhir["kamera_jeda"]:
            return jsonify(ok=True, jeda=True, pesan="Kamera sedang dijeda dari web"), 200
        data = request.get_data()

    if not data or len(data) < 100:
        return jsonify(ok=False, pesan="Data foto kosong"), 400

    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        return jsonify(ok=False, pesan="Bukan file JPEG yang valid"), 400

    # Perkecil otomatis foto uji beresolusi besar agar RAM server tidak penuh (mencegah HTTP 502)
    h, w = arr.shape[:2]
    if w > 800:
        skala = 800.0 / w
        arr = cv2.resize(arr, (800, int(h * skala)), interpolation=cv2.INTER_AREA)
        ok_enc, buf = cv2.imencode(".jpg", arr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if ok_enc:
            data = buf.tobytes()

    if request.headers.get("X-Cam-IP"):
        terakhir["kamera_ip"] = request.headers.get("X-Cam-IP")

    nama = nama_baru()
    (CAPTURE_DIR / nama).write_bytes(data)
    bersihkan_foto_lama()
    try:
        r = proses_foto(nama, catat=not dari_web)
        ringkas = {z["nama"]: f'{z["perkiraan"]}/{z["kapasitas"]}' for z in r["zona"]}
        print(f"[{datetime.now():%H:%M:%S}] Foto {nama} diterima ({r['metode']}). Motor: {ringkas or 'zona belum diatur'}")
        return jsonify(ok=True, file=nama, zona=r["zona"])
    except Exception as e:
        print("Gagal memproses:", e)
        return jsonify(ok=True, file=nama, pesan="Tersimpan, tetapi gagal diproses: " + str(e))


# ---------------- kontrol jeda kamera ----------------
@app.get("/api/kamera/jeda")
def api_kamera_jeda_get():
    return jsonify(ok=True, jeda=terakhir["kamera_jeda"])


@app.post("/api/kamera/jeda")
@perlu_kunci
def api_kamera_jeda_set():
    isi = request.get_json(silent=True) or {}
    if "jeda" in isi:
        terakhir["kamera_jeda"] = bool(isi["jeda"])
    else:
        terakhir["kamera_jeda"] = not terakhir["kamera_jeda"]
    if terakhir["kamera_jeda"]:
        live["frame"] = None
    return jsonify(ok=True, jeda=terakhir["kamera_jeda"])


# ---------------- live view (seperti CCTV) ----------------
def live_diminta():
    return (not terakhir["kamera_jeda"]) and (time.time() - live["penonton"] < LIVE_PENONTON_DETIK)


def teks_perlu():
    jeda_val = "1" if terakhir["kamera_jeda"] else "0"
    perlu_val = "1" if live_diminta() else "0"
    resp = make_response(f"perlu={perlu_val}&jeda={jeda_val}")
    resp.headers["Content-Type"] = "text/plain"
    return resp


@app.get("/live/perlu")
def live_perlu():
    return teks_perlu()


@app.post("/live")
@perlu_kunci
def live_terima():
    if terakhir["kamera_jeda"]:
        return teks_perlu()
    data = request.get_data()
    if len(data) < 100 or not data.startswith(b"\xff\xd8"):
        return "Bukan JPEG", 400
    if len(data) > LIVE_MAKS_BYTE:
        return "Frame terlalu besar", 413
    live["frame"] = (data, time.time())
    return teks_perlu()


@app.get("/live.jpg")
def live_lihat():
    if terakhir["kamera_jeda"]:
        return "", 204
    live["penonton"] = time.time()
    frame = live["frame"]
    if not frame:
        return "", 204
    data, waktu = frame
    resp = make_response(data)
    resp.headers["Content-Type"] = "image/jpeg"
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["X-Umur-Frame"] = f"{time.time() - waktu:.1f}"
    return resp


# ---------------- API untuk web ----------------
@app.get("/api/status")
def api_status():
    h = terakhir["hasil"]
    foto = daftar_foto()
    umur = None
    if foto:
        umur = (datetime.now() - waktu_dari_nama(foto[0])).total_seconds()
    return jsonify(hasil=h, kamera_online=umur is not None and umur < BATAS_ONLINE_DETIK,
                   umur_foto_detik=umur, jumlah_foto=len(foto), konfig=konfig(),
                   kamera_ip=terakhir["kamera_ip"], kamera_jeda=terakhir["kamera_jeda"])


@app.get("/api/riwayat")
def api_riwayat():
    if not LOG_FILE.exists():
        return jsonify(data=[])
    jam = float(request.args.get("jam", 24))
    batas = datetime.now().timestamp() - jam * 3600
    per_foto = {}
    with LOG_FILE.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                t = datetime.fromisoformat(row["waktu"])
            except Exception:
                continue
            if t.timestamp() < batas:
                continue
            p = per_foto.setdefault(row["file"], {"waktu": row["waktu"], "file": row["file"], "zona": {}, "terisi": 0, "total": 0})
            p["zona"][row["zona"]] = int(row["persen"])
            p["terisi"] += int(row["terisi"]); p["total"] += int(row["total"])
    data = sorted(per_foto.values(), key=lambda x: x["waktu"])
    for p in data:
        p["persen"] = round(p["terisi"] / p["total"] * 100) if p["total"] else 0
    return jsonify(data=data[-500:])


@app.get("/api/zona")
def api_zona_get():
    return jsonify(zona=zona(), abaikan=abaikan(), dari_grid_lama=not ZONA_FILE.exists() and GRID_FILE.exists())


@app.post("/api/zona")
@perlu_kunci
def api_zona_set():
    isi = request.get_json(force=True) or {}
    zn = pipeline.rapikan_zona(isi.get("zona"))
    if isi.get("zona") and not zn:
        return jsonify(ok=False, pesan="Zona tidak valid (butuh nama unik, 3-12 titik, kapasitas)"), 400
    ab = pipeline.rapikan_abaikan(isi.get("abaikan"))
    tulis_json(ZONA_FILE, {"zona": zn, "abaikan": ab})
    proses_ulang_terakhir()
    return jsonify(ok=True, zona=zn, abaikan=ab)


@app.get("/api/konfig")
def api_konfig_get():
    return jsonify(konfig())


@app.post("/api/konfig")
@perlu_kunci
def api_konfig_set():
    isi = request.get_json(force=True) or {}
    k = konfig()
    angka = ("clahe_clip", "clahe_tile", "gaussian_d0", "kernel_opening", "kernel_closing",
             "ambang_latar", "yolo_conf", "batas_penuh", "batas_hampir", "ambang_kolom")
    try:
        for a in angka:
            if a in isi:
                k[a] = float(isi[a])
        if isi.get("skenario_utama") in pipeline.SKENARIO:
            k["skenario_utama"] = isi["skenario_utama"]
        if isinstance(isi.get("f_penuh"), dict):
            for s_, v in isi["f_penuh"].items():
                if s_ in pipeline.SKENARIO:
                    k["f_penuh"][s_] = min(1.0, max(0.02, float(v)))
    except (TypeError, ValueError):
        return jsonify(ok=False, pesan="Nilai parameter harus angka"), 400
    simpan_konfig(k)
    proses_ulang_terakhir()
    return jsonify(ok=True, konfig=k)


# ---------------- foto latar kosong (P6) ----------------
@app.get("/api/latar")
def api_latar_info():
    if not LATAR_FILE.exists():
        return jsonify(ada=False)
    return jsonify(ada=True, waktu=datetime.fromtimestamp(LATAR_FILE.stat().st_mtime).isoformat(timespec="seconds"))


@app.post("/api/latar")
@perlu_kunci
def api_latar_set():
    """Jadikan foto tersimpan (json {file}) atau file upload sebagai latar kosong."""
    f = next(iter(request.files.values()), None)
    if f:
        img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
    else:
        nama = nama_aman((request.get_json(silent=True) or {}).get("file", ""))
        img = cv2.imread(str(CAPTURE_DIR / nama))
    if img is None:
        return jsonify(ok=False, pesan="Foto latar tidak bisa dibaca"), 400
    if img.shape[1] > 800:
        img = cv2.resize(img, (800, int(img.shape[0] * 800 / img.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(LATAR_FILE), img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    proses_ulang_terakhir()
    return jsonify(ok=True)


@app.delete("/api/latar")
@perlu_kunci
def api_latar_hapus():
    LATAR_FILE.unlink(missing_ok=True)
    proses_ulang_terakhir()
    return jsonify(ok=True)


@app.get("/latar.jpg")
def api_latar_gambar():
    if not LATAR_FILE.exists():
        abort(404)
    resp = send_from_directory(DATA_DIR, LATAR_FILE.name)
    resp.headers["Cache-Control"] = "no-store"
    return resp


# ---------------- foto, label jumlah, evaluasi ----------------
@app.get("/api/foto")
def api_foto():
    lbl = label_semua()
    ktk = baca_json(KOTAK_FILE, {})
    return jsonify([{"file": f, "berlabel": f in lbl, "uji": bool(lbl.get(f, {}).get("uji")),
                     "berkotak": f in ktk} for f in daftar_foto()[:300]])


def nama_aman(nama):
    if not nama or "/" in nama or "\\" in nama or ".." in nama or not nama.endswith(".jpg"):
        abort(400)
    return nama


@app.post("/api/proses/<nama>")
@perlu_kunci
def api_proses(nama):
    nama = nama_aman(nama)
    if not (CAPTURE_DIR / nama).exists():
        abort(404)
    return jsonify(proses_foto(nama, catat=False))


@app.get("/api/prediksi/<nama>")
def api_prediksi(nama):
    """Perkiraan jumlah motor per zona (klasik dan YOLO) untuk mengisi otomatis form label."""
    nama = nama_aman(nama)
    img = cv2.imread(str(CAPTURE_DIR / nama))
    if img is None:
        abort(404)
    zn, k = zona(), konfig()
    r = pipeline.olah(img, zn, k, latar())
    out = {"klasik": {z["nama"]: z["perkiraan"] for z in r["zona"]}, "yolo": None}
    if yolo.MODEL_FILE.exists():
        try:
            h, w = img.shape[:2]
            out["yolo"] = yolo.hitung_per_zona(yolo.deteksi_cache(nama, img, float(k["yolo_conf"])), zn, w, h)
        except Exception as e:
            out["pesan_yolo"] = str(e)[:200]
    return jsonify(out)


@app.get("/api/label/<nama>")
def api_label_get(nama):
    return jsonify(label_semua().get(nama_aman(nama)))


@app.post("/api/label")
@perlu_kunci
def api_label_set():
    isi = request.get_json(force=True) or {}
    nama = nama_aman(isi.get("file", ""))
    try:
        jumlah = {str(a): max(0, int(b)) for a, b in (isi.get("jumlah") or {}).items() if b not in (None, "")}
    except (TypeError, ValueError):
        return jsonify(ok=False, pesan="Jumlah motor harus bilangan bulat"), 400
    with kunci:
        lbl = baca_json(LABEL_FILE, {})
        if isi.get("hapus"):
            lbl.pop(nama, None)
        else:
            lbl[nama] = {"jumlah": jumlah, "uji": bool(isi.get("uji"))}
        tulis_json(LABEL_FILE, lbl)
    return jsonify(ok=True, jumlah_foto_berlabel=len(label_semua()))


@app.get("/api/evaluasi")
def api_evaluasi():
    zn, k, ref = zona(), konfig(), latar()
    if not zn:
        return jsonify(ok=False, pesan="Zona belum diatur.")
    data = []
    for nama, v in label_semua().items():
        img = cv2.imread(str(CAPTURE_DIR / nama))
        if img is not None and v["jumlah"]:
            data.append({"nama": nama, "img": img, "jumlah": v["jumlah"], "uji": v.get("uji", False)})
    if not data:
        return jsonify(ok=False, pesan="Belum ada foto yang diberi label jumlah motor.")
    hasil = pipeline.evaluasi(data, zn, k, ref)
    pesan_yolo = None
    if yolo.MODEL_FILE.exists():
        try:
            pred = {}
            for d in data:
                h, w = d["img"].shape[:2]
                jml = yolo.hitung_per_zona(yolo.deteksi_cache(d["nama"], d["img"], float(k["yolo_conf"])), zn, w, h)
                for zn_, n in jml.items():
                    pred[(d["nama"], zn_)] = n
            hasil["skenario"]["YOLO"] = {"nama": yolo.info().get("nama") or "YOLO",
                                         "kini": pipeline.skor_hitungan(pred, hasil["baris"], k)}
        except Exception as e:
            pesan_yolo = "YOLO gagal dijalankan: " + str(e)[:200]
    else:
        pesan_yolo = "YOLO dilewati karena model belum ada."
    if ref is None:
        pesan_yolo = (pesan_yolo + " " if pesan_yolo else "") + "P6 dilewati karena foto latar kosong belum diatur."
    hasil.pop("baris")
    return jsonify(ok=True, jumlah_foto=len(data), metode_utama=metode_utama(),
                   pesan=pesan_yolo, yolo=yolo.info(), **hasil)


@app.post("/api/kalibrasi")
@perlu_kunci
def api_kalibrasi():
    """Simpan f_penuh hasil kalibrasi (dikirim web dari tabel evaluasi)."""
    isi = request.get_json(force=True) or {}
    k = konfig()
    for s_, v in (isi.get("f_penuh") or {}).items():
        if s_ in pipeline.SKENARIO:
            k["f_penuh"][s_] = min(1.0, max(0.02, float(v)))
    if isi.get("skenario_utama") in pipeline.SKENARIO:
        k["skenario_utama"] = isi["skenario_utama"]
    if isi.get("ambang_kolom") is not None:
        k["ambang_kolom"] = min(0.9, max(0.01, float(isi["ambang_kolom"])))
    simpan_konfig(k)
    # f_penuh per zona: {"f_zona": {"P4": {"A": 0.5, ...}}}; zona tanpa nilai memakai f global
    if isinstance(isi.get("f_zona"), dict):
        zn = zona()
        for s_, peta in isi["f_zona"].items():
            if s_ not in pipeline.SKENARIO or not isinstance(peta, dict):
                continue
            for z in zn:
                fz = dict(z.get("f_penuh") or {})
                if z["nama"] in peta:
                    fz[s_] = peta[z["nama"]]
                else:
                    fz.pop(s_, None)
                z["f_penuh"] = fz
        tulis_json(ZONA_FILE, {"zona": pipeline.rapikan_zona(zn), "abaikan": abaikan()})
    proses_ulang_terakhir()
    return jsonify(ok=True, konfig=k)


# ---------------- YOLO: label kotak, dataset, model ----------------
@app.get("/api/yolo/info")
def api_yolo_info():
    ktk = baca_json(KOTAK_FILE, {})
    return jsonify(**yolo.info(), metode_utama=metode_utama(), foto_berkotak=len(ktk),
                   jumlah_kotak=sum(len(v) for v in ktk.values()))


@app.get("/api/yolo/prediksi/<nama>")
def api_yolo_prediksi(nama):
    nama = nama_aman(nama)
    img = cv2.imread(str(CAPTURE_DIR / nama))
    if img is None:
        abort(404)
    if not yolo.MODEL_FILE.exists():
        return jsonify(ok=False, pesan="Model YOLO belum ada, kotak harus digambar manual.", kotak=[])
    try:
        kotak = yolo.deteksi_cache(nama, img, float(konfig()["yolo_conf"]))
    except Exception as e:
        return jsonify(ok=False, pesan="YOLO gagal: " + str(e)[:200], kotak=[])
    return jsonify(ok=True, kotak=[b[:4] for b in kotak], skor=[b[4] for b in kotak])


@app.get("/api/kotak/<nama>")
def api_kotak_get(nama):
    return jsonify(baca_json(KOTAK_FILE, {}).get(nama_aman(nama)))


@app.post("/api/kotak")
@perlu_kunci
def api_kotak_set():
    isi = request.get_json(force=True) or {}
    nama = nama_aman(isi.get("file", ""))
    if not (CAPTURE_DIR / nama).exists():
        return jsonify(ok=False, pesan="Foto tidak ditemukan"), 404
    try:
        kotak = [[round(float(v), 1) for v in b[:4]] for b in isi.get("kotak", []) if len(b) >= 4]
    except (TypeError, ValueError):
        return jsonify(ok=False, pesan="Format kotak salah"), 400
    kotak = [b for b in kotak if b[2] >= 2 and b[3] >= 2]
    with kunci:
        ktk = baca_json(KOTAK_FILE, {})
        ktk[nama] = kotak
        tulis_json(KOTAK_FILE, ktk)
    return jsonify(ok=True, foto_berkotak=len(ktk))


@app.delete("/api/kotak/<nama>")
@perlu_kunci
def api_kotak_hapus(nama):
    nama = nama_aman(nama)
    with kunci:
        ktk = baca_json(KOTAK_FILE, {})
        ktk.pop(nama, None)
        tulis_json(KOTAK_FILE, ktk)
    return jsonify(ok=True, foto_berkotak=len(ktk))


@app.get("/api/yolo/dataset.zip")
@perlu_kunci
def api_yolo_dataset():
    ktk = baca_json(KOTAK_FILE, {})
    foto = sorted(n for n in ktk if (CAPTURE_DIR / n).exists())
    if len(foto) < 2:
        return jsonify(ok=False, pesan="Minimal 2 foto berlabel kotak untuk membuat dataset."), 400
    acak = random.Random(42)
    acak.shuffle(foto)
    n_val = max(1, round(len(foto) * 0.2))
    bagian = {"val": foto[:n_val], "train": foto[n_val:]}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for split, daftar in bagian.items():
            for nama in daftar:
                data = (CAPTURE_DIR / nama).read_bytes()
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                h, w = img.shape[:2]
                baris = []
                for x, y, bw, bh in ktk[nama]:
                    cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
                    baris.append(f"0 {min(max(cx, 0), 1):.6f} {min(max(cy, 0), 1):.6f} "
                                 f"{min(bw / w, 1):.6f} {min(bh / h, 1):.6f}")
                z.writestr(f"dataset/images/{split}/{nama}", data)
                z.writestr(f"dataset/labels/{split}/{nama[:-4]}.txt", "\n".join(baris))
        z.writestr("dataset/data.yaml", "path: dataset\ntrain: images/train\nval: images/val\nnames:\n  0: motor\n")
        z.writestr("dataset/README.txt",
                   f"Dataset Smart Parking Vision - {len(foto)} foto ({len(bagian['train'])} train, {len(bagian['val'])} val), "
                   f"{sum(len(ktk[n]) for n in foto)} kotak motor.\nUpload zip ini di notebook Google Colab (training/latih_yolo_colab.ipynb).\n")
    buf.seek(0)
    resp = make_response(buf.read())
    resp.headers["Content-Type"] = "application/zip"
    resp.headers["Content-Disposition"] = f"attachment; filename=dataset_parkir_{datetime.now():%Y%m%d_%H%M}.zip"
    return resp


@app.post("/api/yolo/model")
@perlu_kunci
def api_yolo_model_upload():
    f = next(iter(request.files.values()), None)
    data = f.read(MAKS_MODEL_BYTE + 1) if f else b""
    if len(data) < 1000:
        return jsonify(ok=False, pesan="File model kosong"), 400
    if len(data) > MAKS_MODEL_BYTE:
        return jsonify(ok=False, pesan="File model terlalu besar (maks 80 MB). Pakai varian yolov8n/yolo11n."), 413
    try:
        info = yolo.simpan_model(data, f.filename or "")
    except ValueError as e:
        return jsonify(ok=False, pesan=str(e)), 400
    proses_ulang_terakhir()
    return jsonify(ok=True, **info)


@app.get("/api/yolo/model")
def api_yolo_model_unduh():
    if not yolo.MODEL_FILE.exists():
        abort(404)
    return send_from_directory(yolo.MODEL_DIR, yolo.MODEL_FILE.name, as_attachment=True)


@app.get("/api/yolo/meta")
def api_yolo_meta():
    if not yolo.META_FILE.exists():
        abort(404)
    return send_from_directory(yolo.MODEL_DIR, yolo.META_FILE.name, as_attachment=True)


@app.get("/api/info")
def api_info():
    return jsonify(perlu_kunci=bool(KUNCI_ADMIN), di_cloud=DI_CLOUD)


@app.get("/api/ekspor")
def api_ekspor():
    return jsonify(zona={"zona": zona(), "abaikan": abaikan()}, konfig={a: b for a, b in konfig().items() if not a.startswith("_")}, label=label_semua(), kotak=baca_json(KOTAK_FILE, {}))


@app.get("/foto/<path:nama>")
def kirim_foto(nama):
    return send_from_directory(CAPTURE_DIR, nama)


@app.get("/hasil/<path:nama>")
def kirim_hasil(nama):
    resp = send_from_directory(HASIL_DIR, nama)
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/")
def beranda():
    return send_from_directory(BASE / "web", "index.html")


def ip_lokal():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def siaran_server():
    if DI_CLOUD:
        return
    def jalan():
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        while True:
            try:
                sock.sendto(f"SPV-SERVER:{PORT}".encode(), ("255.255.255.255", 5001))
            except OSError:
                pass
            time.sleep(3)
    threading.Thread(target=jalan, daemon=True).start()


def mulai():
    foto = daftar_foto()
    if foto:
        try:
            proses_foto(foto[0], catat=False)
        except Exception as e:
            print("Lewati foto terakhir:", e)


mulai()
siaran_server()

if __name__ == "__main__":
    ip = ip_lokal()
    print("=" * 60)
    print(" Smart Parking Vision - server berjalan")
    print(f" Web pemantauan : http://{ip}:{PORT}")
    print(f" ESP32-CAM akan menemukan server ini otomatis (atau isi IP manual: {ip})")
    print(" Jika Windows Firewall bertanya, pilih Allow (Private dan Public).")
    print(f" Folder foto    : {CAPTURE_DIR}")
    print("=" * 60)
    app.run(host="0.0.0.0", port=PORT, debug=False, threaded=True)