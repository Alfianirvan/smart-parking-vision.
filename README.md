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
6. Buka alamat web, tab **Atur Grid**, tandai zona parkir, lalu **Simpan grid**
   (akan diminta kunci admin).

Catatan versi gratis Render:
- Server "tidur" jika 15 menit tidak ada akses. Karena ESP32-CAM mengirim foto tiap 30 detik,
  server tetap aktif selama kamera menyala. Foto pertama setelah tidur bisa butuh ±1 menit.
- Data di server bisa terhapus saat restart atau deploy ulang. Setelah grid dan label selesai,
  buka tab **Pengaturan → Unduh cadangan data**, lalu upload `grid.json`, `konfig.json`,
  dan `label.json` ke folder `data/` di GitHub agar dimuat otomatis.

## B. Mode lokal (tanpa internet, untuk uji)

Klik dua kali `jalankan.bat`, lalu buka alamat yang muncul (misalnya `http://192.168.100.196:5000`).
Pakai firmware `parkir_esp32cam.ino` yang asli dengan `SERVER_IP` = IP laptop.

## Fitur web
- **Pemantauan**: foto hasil deteksi, % penuh dan sisa tempat tiap zona, grafik, riwayat.
- **Tahap Pengolahan**: gambar hasil tiap tahap beserta babnya.
- **Atur Grid**: seret di atas foto untuk membuat zona dan sel virtual.
- **Label & Evaluasi**: label manual dan perhitungan akurasi, precision, recall P0-P4.
- **Pengaturan**: ambang, D0, kernel morfologi, CLAHE, cadangan data.
