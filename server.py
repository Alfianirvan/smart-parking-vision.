"""
Server Smart Parking Vision
- Menerima foto dari ESP32-CAM  : POST /upload  (body = JPEG mentah, sesuai parkir_esp32cam.ino)
- Mengolah foto dengan pipeline.py, menyimpan hasil dan log CSV
- Menyajikan web pemantauan     : http://<IP laptop>:5000

Jalankan lokal :  python server.py
Jalankan cloud :  gunicorn server:app  (lihat render.yaml)
"""
import csv
import json
import os
import socket
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory, abort
from functools import wraps

import pipeline

BASE = Path(__file__).resolve().parent
DI_CLOUD = bool(os.environ.get("RENDER"))          # Render mengisi variabel RENDER otomatis
CAPTURE_DIR = Path(os.environ.get("CAPTURE_DIR", "/tmp/capture" if DI_CLOUD else Path.home() / "capture"))
HASIL_DIR = BASE / "hasil"                                                  # foto hasil & tahap
DATA_DIR = BASE / "data"
GRID_FILE = DATA_DIR / "grid.json"
KONFIG_FILE = DATA_DIR / "konfig.json"
LABEL_FILE = DATA_DIR / "label.json"
LOG_FILE = DATA_DIR / "log_status.csv"
PORT = int(os.environ.get("PORT", 5000))
BATAS_ONLINE_DETIK = 90          # ESP32-CAM mengirim tiap 30 detik
MAKS_FOTO = int(os.environ.get("MAKS_FOTO", 400))   # foto lama dihapus agar disk server tidak penuh
KUNCI_ADMIN = os.environ.get("KUNCI_ADMIN", "")     # kosong = tanpa kunci (mode lokal)

for d in (CAPTURE_DIR, HASIL_DIR, DATA_DIR):
    d.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, static_folder=str(BASE / "web"), static_url_path="")
kunci = threading.Lock()
terakhir = {"hasil": None, "kamera_ip": None}   # hasil olah foto terakhir + IP ESP32-CAM


# ---------------- keamanan ----------------
def perlu_kunci(f):
    """Upload foto dan perubahan pengaturan wajib menyertakan kunci jika KUNCI_ADMIN diisi."""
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
    return {**pipeline.KONFIG_BAWAAN, **baca_json(KONFIG_FILE, {})}


def grid():
    return baca_json(GRID_FILE, {"zona": []})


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
    lbl = baca_json(LABEL_FILE, {})
    for nama in daftar_foto()[MAKS_FOTO:]:
        if nama not in lbl:
            try:
                (CAPTURE_DIR / nama).unlink()
            except OSError:
                pass


# ---------------- proses ----------------
def proses_foto(nama, catat=True):
    img = cv2.imread(str(CAPTURE_DIR / nama))
    if img is None:
        raise ValueError("Foto tidak bisa dibaca: " + nama)
    g = grid()
    r = pipeline.olah(img, g, konfig())
    with kunci:
        for k, v in r["tahap"].items():
            cv2.imwrite(str(HASIL_DIR / f"tahap_{k}.jpg"), v)
        cv2.imwrite(str(HASIL_DIR / "hasil_terakhir.jpg"), pipeline.gambar_hasil(img, r))
        waktu = waktu_dari_nama(nama)
        ringkas = {
            "file": nama,
            "waktu": waktu.isoformat(timespec="seconds"),
            "zona": r["zona"],
            "sel": [{k: s[k] for k in ("zona", "baris", "kolom", "rasio", "terisi")} for s in r["sel"]],
            "total_sel": len(r["sel"]),
            "terisi": sum(z["terisi"] for z in r["zona"]),
            "grid_ada": bool(g.get("zona")),
            "versi": time.time(),
        }
        terakhir["hasil"] = ringkas
        if catat and g.get("zona"):
            baru = not LOG_FILE.exists()
            with LOG_FILE.open("a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if baru:
                    w.writerow(["waktu", "file", "zona", "terisi", "total", "persen", "sisa"])
                for z in r["zona"]:
                    w.writerow([ringkas["waktu"], nama, z["nama"], z["terisi"], z["total"], z["persen"], z["sisa"]])
    return ringkas


# ---------------- terima foto ----------------
@app.post("/upload")
@perlu_kunci
def upload():
    if (request.content_type or "").startswith("multipart/form-data"):
        f = next(iter(request.files.values()), None)           # unggah dari web
        data = f.read() if f else b""
    else:
        data = request.get_data()                              # JPEG mentah dari ESP32-CAM
    if not data or len(data) < 100:
        return jsonify(ok=False, pesan="Data foto kosong"), 400
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        return jsonify(ok=False, pesan="Bukan file JPEG yang valid"), 400
    if request.headers.get("X-Cam-IP"):
        terakhir["kamera_ip"] = request.headers.get("X-Cam-IP")
    nama = nama_baru()
    (CAPTURE_DIR / nama).write_bytes(data)
    bersihkan_foto_lama()
    try:
        r = proses_foto(nama)
        ringkas = {z["nama"]: f'{z["persen"]}%' for z in r["zona"]}
        print(f"[{datetime.now():%H:%M:%S}] Foto {nama} diterima. Kepadatan: {ringkas or 'grid belum diatur'}")
        return jsonify(ok=True, file=nama, zona=r["zona"])
    except Exception as e:
        print("Gagal memproses:", e)
        return jsonify(ok=True, file=nama, pesan="Tersimpan, tetapi gagal diproses: " + str(e))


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
                   kamera_ip=terakhir["kamera_ip"])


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


@app.get("/api/grid")
def api_grid_get():
    return jsonify(grid())


@app.post("/api/grid")
@perlu_kunci
def api_grid_set():
    g = request.get_json(force=True)
    if not isinstance(g, dict) or "zona" not in g:
        return jsonify(ok=False, pesan="Format grid salah"), 400
    tulis_json(GRID_FILE, g)
    foto = daftar_foto()
    if foto:
        proses_foto(foto[0], catat=False)
    return jsonify(ok=True)


@app.get("/api/konfig")
def api_konfig_get():
    return jsonify(konfig())


@app.post("/api/konfig")
@perlu_kunci
def api_konfig_set():
    isi = request.get_json(force=True) or {}
    k = konfig()
    for kunci_ in pipeline.KONFIG_BAWAAN:
        if kunci_ in isi:
            k[kunci_] = float(isi[kunci_])
    tulis_json(KONFIG_FILE, k)
    foto = daftar_foto()
    if foto:
        proses_foto(foto[0], catat=False)
    return jsonify(ok=True, konfig=k)


@app.get("/api/foto")
def api_foto():
    lbl = baca_json(LABEL_FILE, {})
    return jsonify([{"file": f, "berlabel": f in lbl} for f in daftar_foto()[:200]])


@app.post("/api/proses/<nama>")
@perlu_kunci
def api_proses(nama):
    """Jadikan foto lama sebagai hasil terakhir (untuk uji tanpa kamera)."""
    if not (CAPTURE_DIR / nama).exists():
        abort(404)
    return jsonify(proses_foto(nama, catat=False))


@app.get("/api/prediksi/<nama>")
def api_prediksi(nama):
    """Prediksi status sel sebuah foto tanpa mengubah tampilan pemantauan (untuk pelabelan)."""
    img = cv2.imread(str(CAPTURE_DIR / nama))
    if img is None:
        abort(404)
    r = pipeline.olah(img, grid(), konfig())
    return jsonify(sel=[{k: s[k] for k in ("zona", "baris", "kolom", "rasio", "terisi")} for s in r["sel"]])


@app.get("/api/label/<nama>")
def api_label_get(nama):
    return jsonify(baca_json(LABEL_FILE, {}).get(nama))


@app.post("/api/label")
@perlu_kunci
def api_label_set():
    isi = request.get_json(force=True)
    lbl = baca_json(LABEL_FILE, {})
    lbl[isi["file"]] = [int(x) for x in isi["sel"]]
    tulis_json(LABEL_FILE, lbl)
    return jsonify(ok=True, jumlah_foto_berlabel=len(lbl))


@app.get("/api/evaluasi")
def api_evaluasi():
    lbl = baca_json(LABEL_FILE, {})
    g = grid()
    n_sel = len(pipeline.daftar_sel(g))
    data = []
    for nama, label in lbl.items():
        img = cv2.imread(str(CAPTURE_DIR / nama))
        if img is not None and len(label) == n_sel:
            data.append((img, g, label))
    if not data:
        return jsonify(ok=False, pesan="Belum ada foto berlabel yang cocok dengan grid saat ini.")
    return jsonify(ok=True, jumlah_foto=len(data), hasil=pipeline.evaluasi(data, konfig()))


@app.get("/api/info")
def api_info():
    return jsonify(perlu_kunci=bool(KUNCI_ADMIN), di_cloud=DI_CLOUD)


@app.get("/api/ekspor")
def api_ekspor():
    """Unduh grid, konfigurasi, dan label agar bisa disimpan permanen di folder data/ repo."""
    return jsonify(grid=grid(), konfig=konfig(), label=baca_json(LABEL_FILE, {}))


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
    """Umumkan server ke jaringan lokal agar ESP32-CAM bisa menemukannya otomatis (UDP port 5001)."""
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


mulai()   # dijalankan juga saat server dimuat oleh gunicorn di cloud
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
