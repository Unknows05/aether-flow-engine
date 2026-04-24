# 🚀 Binance Perpetual HFT Screener V2.2

Sistem pemindaian HFT (High-Frequency Trading) profesional untuk Binance Futures. Menggabungkan **Reactive Triage Engine**, **Market Microstructure (CVD/OBI)**, dan **Adaptive Bayesian Learning**.

---

## 💎 Fitur Unggulan V2.2 (Terbaru)

### 1. Reactive Triage Engine (Radar Otomatis)
Sistem memantau seluruh koin di Binance secara cerdas:
- **Radar**: Memantau 250+ koin di Binance Futures melalui Websocket secara real-time.
- **Deep Scan**: Hanya koin yang sedang "panas" (volatilitas > 2%) yang akan dianalisis secara mendalam. Ini menghemat penggunaan CPU Anda.

### 2. Market Microstructure (Whale Tracker)
- **CVD & OBI**: Melacak apakah Whale sedang beli (Buy) atau jual (Sell) secara agresif.
- **Liquidation Heatmap**: Melihat zona harga yang akan "dihuru-hara" oleh market sebagai target TP.

### 3. Dashboard Trader-Friendly
- **One-Click Copy**: Klik angka TP/SL untuk menyalinnya secara instan.
- **High Contrast**: Warna cerah (Neon) agar angka mudah dibaca dengan cepat.
- **TP/SL Targets**: Angka target harga sudah dihitung otomatis menggunakan ATR.

---

## 🛠 Instalasi & Cara Menjalankan

### 1. Persiapan (Semua OS)
Pastikan Anda sudah menginstal **Python 3.10** ke atas.
- Download atau Clone folder ini.
- Buka Terminal (Linux/Mac) atau PowerShell (Windows).
- Masuk ke folder proyek: `cd nama-folder-proyek`

### 2. Instalasi Library
Ketik perintah ini untuk menginstal semua bahan pendukung:
```bash
pip install -r requirements.txt
```

### 3. Cara Menjalankan

#### **Pengguna Linux / macOS:**
Ketik dua perintah ini di terminal:
```bash
export PYTHONPATH=.
python3 api.py
```

#### **Pengguna Windows (PowerShell):**
Ketik dua perintah ini di PowerShell:
```powershell
$env:PYTHONPATH="."
python api.py
```

---

## 🚀 Pengoperasian 24/7 & Manajemen Server

### 1. Cara Mematikan Sistem (Shutdown)
- **Terminal/PowerShell**: Tekan **`Ctrl + C`** di keyboard.
- **Linux (Background)**: Ketik perintah `pkill -f api.py`.

### 2. Menjalankan di Server (VPS Linux) agar Auto-Start
Gunakan `systemd` agar sistem otomatis nyala saat server reboot dan otomatis restart jika crash.
```bash
# 1. Copy file service ke sistem (pastikan path di dalam file .service sudah benar)
sudo cp coin-screener.service /etc/systemd/system/

# 2. Reload dan Aktifkan
sudo systemctl daemon-reload
sudo systemctl enable coin-screener

# 3. Jalankan Sistem
sudo systemctl start coin-screener

# 4. Cek Status & Log
sudo systemctl status coin-screener
sudo journalctl -u coin-screener -f
```

---

## 🔍 Cara Memastikan Sistem Sudah Jalan

1.  **Buka Dashboard**: Akses melalui browser Anda:
    👉 **`http://localhost:8000/v2`**
    Jika muncul dashboard hitam, berarti sistem sukses berjalan.

2.  **Tunggu Data Muncul**: Tunggu 1-5 menit sampai sistem selesai melakukan pemindaian (scan) pertama secara otomatis.

3.  **Cek Status API**: Anda bisa cek data mentah server di:
    👉 **`http://localhost:8000/api/status`**

---

## 🏗 Struktur Proyek
- `api.py`: Server utama dan penjadwalan scan.
- `src/engine_v2.py`: Otak pemindaian koin.
- `src/enhanced_data.py`: Pengambil data CVD/OBI dari Binance.
- `src/database.py`: Database SQLite untuk menyimpan sejarah trade.

---

## 🆘 Bantuan (Troubleshooting)

- **Error "ModuleNotFound"**: Wajib menjalankan `export PYTHONPATH=.` (Linux) atau `$env:PYTHONPATH="."` (Windows).
- **Port 8000 Busy**: Jalankan `lsof -ti:8000 | xargs kill -9` untuk mematikan server lama yang masih menggantung.
- **Data Tidak Muncul**: Cek koneksi internet dan pastikan tidak ada firewall yang memblokir akses ke API Binance.

---

## 📜 Lisensi
MIT License - Dikembangkan untuk komunitas trader crypto.