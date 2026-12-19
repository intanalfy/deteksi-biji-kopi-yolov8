# Deteksi Jenis Biji Kopi dengan YOLOv8 & Streamlit

Aplikasi web untuk tugas besar mata kuliah **Pengolahan Citra** yang berfungsi mendeteksi dan mengklasifikasikan jenis biji kopi (**Arabika**, **Liberika**, dan **Robusta**) menggunakan model **YOLOv8s** dari library Ultralytics.

## Fitur Utama
- Dua mode deteksi:
  - **Satu biji per foto (`best_utama.pt`, imgsz 640)**
  - **Banyak biji per foto / eksperimental (`best_campur.pt`, imgsz 960)**
- Pengaturan ambang keyakinan (*confidence threshold*) interaktif.
- Input gambar melalui unggah file (`JPG`, `JPEG`, `PNG`) atau kamera langsung.
- Visualisasi hasil deteksi dengan kotak pembatas, label, ringkasan jumlah, dan rata-rata keyakinan (%).
- Fitur unduh gambar hasil deteksi dalam format `PNG`.

## Menjalankan di Lokal
1. Instal dependensi:
   ```bash
   pip install -r requirements.txt