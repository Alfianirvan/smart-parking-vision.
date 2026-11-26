"""
Deteksi motor dengan YOLO (format ONNX) memakai OpenCV DNN.

Sengaja TANPA PyTorch/Ultralytics agar muat di server Render gratis (RAM 512 MB):
OpenCV sudah terpasang untuk pipeline citra, jadi tidak ada dependensi baru.
Dipakai sebagai skenario pembanding P5 di tab Evaluasi dan untuk mengisi
otomatis label kotak. Pelatihan dilakukan di Google Colab (training/).

Model dicari di server/model/yolo.onnx:
  - model pra-latih COCO (80 kelas)  -> kelas motorcycle = id 3
  - model hasil latih sendiri (1 kelas "motor") -> id 0
Jumlah kelas dibaca otomatis dari bentuk output model.
"""
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "model"
MODEL_FILE = MODEL_DIR / "yolo.onnx"
META_FILE = MODEL_DIR / "yolo_meta.json"
COCO_MOTOR = 3

_kunci = threading.Lock()          # cv2.dnn.Net tidak aman dipakai beberapa thread sekaligus
_net = None
_versi = None                      # mtime file model yang sedang dimuat
_nc = None                         # jumlah kelas, diketahui setelah inferensi pertama
_cache = {}                        # (nama_foto, versi, conf) -> kotak


def _meta():
    try:
        return json.loads(META_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _muat():
    """Muat (ulang) model jika file berubah. Mengembalikan net atau None."""
    global _net, _versi, _nc
    if not MODEL_FILE.exists():
        _net, _versi, _nc = None, None, None
        return None
    v = MODEL_FILE.stat().st_mtime
    if _net is None or v != _versi:
        _net = cv2.dnn.readNetFromONNX(str(MODEL_FILE))
        _versi, _nc = v, None
        _cache.clear()
    return _net


def info():
    m = _meta()
    ada = MODEL_FILE.exists()
    sumber = m.get("sumber") or ("kustom" if _nc == 1 else "pralatih" if _nc == 80 else None)
    return {
        "model_ada": ada,
        "nama": m.get("nama") or ("Model latih sendiri" if sumber == "kustom" else "YOLO pra-latih (COCO)" if ada else None),
        "sumber": sumber,
        "dilatih": m.get("dilatih"),
        "map50": m.get("map50"),
        "ukuran_mb": round(MODEL_FILE.stat().st_size / 1e6, 1) if ada else None,
        "imgsz": int(m.get("imgsz", 640)),
    }


def _letterbox(img, s):
    h, w = img.shape[:2]
    r = min(s / h, s / w)
    nw, nh = round(w * r), round(h * r)
    rs = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (s - nh) // 2, (s - nw) // 2
    out = cv2.copyMakeBorder(rs, top, s - nh - top, left, s - nw - left,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, r, left, top


def _motor_ids(nc):
    m = _meta()
    if m.get("motor_ids"):
        return [int(i) for i in m["motor_ids"]]
    return [COCO_MOTOR] if nc == 80 else [0]


def deteksi(img, conf=0.25, iou=0.45):
    """Kembalikan list [x, y, w, h, skor] (piksel foto asli) untuk setiap motor."""
    global _nc
    s = int(_meta().get("imgsz", 640))
    lb, r, left, top = _letterbox(img, s)
    blob = cv2.dnn.blobFromImage(lb, 1 / 255.0, (s, s), swapRB=True, crop=False)
    with _kunci:
        net = _muat()
        if net is None:
            raise RuntimeError("Model YOLO belum ada")
        net.setInput(blob)
        out = net.forward()
    out = np.squeeze(out)

    if out.ndim == 2 and out.shape[0] < out.shape[1]:
        # Format standar Ultralytics: (4 + jumlah_kelas, N) -> cx, cy, w, h, skor per kelas
        out = out.T
        _nc = out.shape[1] - 4
        ids = [i for i in _motor_ids(_nc) if i < _nc]
        skor = out[:, 4:][:, ids].max(axis=1) if ids else np.zeros(len(out))
        pilih = skor >= conf
        b, skor = out[pilih, :4], skor[pilih]
        xywh = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 2], b[:, 3]], axis=1)
    elif out.ndim == 2 and out.shape[1] == 6:
        # Format end-to-end (tanpa NMS): x1, y1, x2, y2, skor, kelas
        ids = set(_motor_ids(None))
        pilih = (out[:, 4] >= conf) & np.isin(out[:, 5].astype(int), list(ids))
        b, skor = out[pilih], out[pilih, 4]
        xywh = np.stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], axis=1)
    else:
        raise RuntimeError(f"Bentuk output model tidak dikenal: {out.shape}")

    if not len(xywh):
        return []
    keep = cv2.dnn.NMSBoxes(xywh.tolist(), skor.tolist(), conf, iou)
    keep = np.array(keep).reshape(-1)
    h, w = img.shape[:2]
    hasil = []
    for i in keep:
        x, y, bw, bh = xywh[i]
        x0 = np.clip((x - left) / r, 0, w); y0 = np.clip((y - top) / r, 0, h)
        x1 = np.clip((x + bw - left) / r, 0, w); y1 = np.clip((y + bh - top) / r, 0, h)
        if x1 - x0 >= 2 and y1 - y0 >= 2:
            hasil.append([round(float(x0), 1), round(float(y0), 1), round(float(x1 - x0), 1),
                          round(float(y1 - y0), 1), round(float(skor[i]), 3)])
    return hasil


def deteksi_cache(nama, img, conf):
    """Seperti deteksi(), tetapi hasil per foto disimpan agar evaluasi berulang cepat."""
    with _kunci:
        _muat()
        kunci_cache = (nama, _versi, round(float(conf), 3))
    if kunci_cache not in _cache:
        if len(_cache) > 2000:
            _cache.clear()
        _cache[kunci_cache] = deteksi(img, conf)
    return _cache[kunci_cache]


def cakupan_sel(sel, kotak, lebar, tinggi, margin=0.0):
    """
    Rasio luas tiap sel yang tertutup kotak motor (0-1).
    Dipakai seperti 'rasio piksel tepi' pada P0-P4, sehingga ambangnya bisa disapu
    dengan cara yang sama di evaluasi.
    """
    masker = np.zeros((int(tinggi), int(lebar)), np.uint8)
    for x, y, w, h, *_ in kotak:
        cv2.rectangle(masker, (int(x), int(y)), (int(x + w), int(y + h)), 1, -1)
    rasio = []
    for s in sel:
        x0 = int(s["x"] + s["w"] * margin); x1 = int(s["x"] + s["w"] * (1 - margin))
        y0 = int(s["y"] + s["h"] * margin); y1 = int(s["y"] + s["h"] * (1 - margin))
        roi = masker[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
        rasio.append(float(roi.mean()) if roi.size else 0.0)
    return rasio


def simpan_model(data, nama_asli=""):
    """Simpan file ONNX hasil upload setelah memastikan OpenCV bisa memuatnya."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    sementara = MODEL_DIR / "yolo_upload.onnx"
    sementara.write_bytes(data)
    try:
        net = cv2.dnn.readNetFromONNX(str(sementara))
        uji = cv2.dnn.blobFromImage(np.zeros((640, 640, 3), np.uint8), 1 / 255.0, (640, 640), swapRB=True)
        net.setInput(uji)
        out = np.squeeze(net.forward())
    except Exception as e:
        sementara.unlink(missing_ok=True)
        raise ValueError("File bukan model YOLO ONNX yang bisa dibaca OpenCV: " + str(e)[:200])
    nc = out.shape[0] - 4 if out.ndim == 2 and out.shape[0] < out.shape[1] else None
    with _kunci:
        sementara.replace(MODEL_FILE)
        kustom = nc != 80
        meta = {"nama": "Model latih sendiri" if kustom else "YOLO pra-latih (COCO)", "sumber": "kustom" if kustom else "pralatih",
                "diunggah": time.strftime("%Y-%m-%d %H:%M"), "file_asli": nama_asli[:120], "imgsz": 640}
        META_FILE.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        _muat()
    return info()
