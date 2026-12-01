# Smart Parking Vision - Server & Web Pemantauan

Alur: **ESP32-CAM → server online (Render) → web pemantauan** yang bisa dibuka dari mana saja.
Server menerima foto, menjalankan pipeline pengolahan citra (grayscale, CLAHE, Gaussian low-pass FFT,
Sobel + Otsu, opening/closing), lalu menghitung kepadatan dan sisa tempat tiap zona.

## A. Online di Render (laptop tidak perlu menyala)

1. **GitHub**: buat repositori baru (misalnya `smart-parking-vision`), lalu klik
   *Add file → Upload files* dan seret **semua isi folder ini** (termasuk folder `web` dan `data`).
2. **Render** (https://render.com): daftar dengan akun GitHub, lalu
   *New → Blueprint* → pilih repositori tadi. Render membaca `render.yaml` otomatis.
3. Saat diminta, isi **KUNCI_ADMIN** dengan kata sandi buatanmu (contoh: `parkirUM2026`).
4. Tunggu proses build selesai (±3-5 menit). Alamat web muncul di atas, misalnya
   `https://smart-parking-vision.onrender.com`.
5. Buka `cloud/parkir_esp32cam_cloud/parkir_esp32cam_cloud.ino`, isi:
   - `SERVER_URL` = alamat Render + `/upload`
   - `KUNCI_ADMIN` = sama dengan langkah 3
   lalu upload ke ESP32-CAM (Board: AI Thinker ESP32-CAM).
6. Buka alamat web, menu **Atur Zona**, klik titik-titik sudut area parkir (poligon), isi kapasitas, lalu **Simpan zona**
   (akan diminta kunci admin).

Catatan versi gratis Render:
- Server "tidur" jika 15 menit tidak ada akses. Karena ESP32-CAM mengirim foto tiap 30 detik,
  server tetap aktif selama kamera menyala. Foto pertama setelah tidur bisa butuh ±1 menit.
- Data di server bisa terhapus saat restart atau deploy ulang. Setelah zona dan label selesai,
  buka tab **Pengaturan → Unduh cadangan data**, lalu upload `zona.json`, `konfig.json`,
  `label.json`, dan `kotak.json` ke folder `data/` di GitHub agar dimuat otomatis.
  Foto yang sudah dilabel juga ikut hilang; label tanpa foto tidak dipakai saat evaluasi/latih.

## B. Mode lokal (tanpa internet, untuk uji)

Klik dua kali `jalankan.bat`, lalu buka alamat yang muncul (misalnya `http://192.168.100.196:5000`).
Pakai firmware `parkir_esp32cam.ino` yang asli dengan `SERVER_IP` = IP laptop.

## Fitur web
- **Pemantauan**: foto hasil deteksi, % penuh dan sisa tempat tiap zona, grafik, riwayat.
- **Live Kamera**: ±1 gambar per detik, hanya saat halaman dibuka.
- **Tahap Pengolahan**: gambar hasil tiap tahap beserta babnya.
- **Atur Zona**: klik titik sudut area parkir (3-12 titik) dan isi kapasitas motor tiap zona.
- **Label & Evaluasi**: label jumlah motor per zona (acuan MAE P0-P4, P6, YOLO) dan label kotak motor (untuk melatih YOLO);
  perhitungan akurasi, precision, recall P0-P5.
- **Model YOLO**: unduh dataset, unggah model hasil latih.
- **Pengaturan**: ambang, D0, kernel morfologi, CLAHE, parameter YOLO, cadangan data.
- Mode terang/gelap (tombol di sidebar).

## YOLO (pembanding P5)
- Server menjalankan model `model/yolo.onnx` lewat OpenCV DNN (tanpa PyTorch, aman untuk RAM 512 MB Render).
  Bawaan: YOLOv8n pra-latih COCO, kelas *motorcycle*.
- Melatih model sendiri: label kotak di web → **Model YOLO → Unduh dataset** → jalankan
  `training/latih_yolo_colab.ipynb` di Google Colab (GPU gratis) → unggah `best.onnx` di web.
- Model yang diunggah lewat web ikut hilang saat Render restart. Simpan permanen dengan menaruh
  `best.onnx` di folder `model/` repositori GitHub dengan nama `yolo.onnx`.
- Lisensi: model dan pustaka Ultralytics berlisensi AGPL-3.0. Aman untuk tugas kuliah/penelitian;
  untuk produk komersial tertutup perlu lisensi enterprise Ultralytics.
