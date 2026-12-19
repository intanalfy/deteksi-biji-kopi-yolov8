import io
import os
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

# Konfigurasi halaman Streamlit (harus menjadi perintah Streamlit pertama)
st.set_page_config(
    page_title="Deteksi Jenis Biji Kopi - YOLOv8",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Definisi konfigurasi mode dan file model
KONFIGURASI_MODE = {
    "Satu biji per foto (model utama)": {
        "file_model": "best_utama.pt",
        "imgsz": 640,
        "catatan": (
            "Gunakan mode ini jika hanya ada **satu biji kopi** di dalam foto "
            "dengan latar belakang polos agar hasil deteksi maksimal."
        ),
        "tipe_alert": "info",
    },
    "Banyak biji per foto (eksperimental)": {
        "file_model": "best_campur.pt",
        "imgsz": 960,
        "catatan": (
            "⚠️ **Mode Eksperimental:** Dirancang untuk mendeteksi banyak biji sekaligus. "
            "Akurasi klasifikasi jenis sekitar **68%** pada uji internal."
        ),
        "tipe_alert": "warning",
    },
}


@st.cache_resource
def muat_model(jalur_model: str) -> YOLO:
    """
    Memuat model YOLOv8 dari file .pt dan menyimpannya di cache resource
    agar tidak dimuat ulang setiap kali interaksi terjadi.
    """
    if not os.path.exists(jalur_model):
        raise FileNotFoundError(
            f"File model '{jalur_model}' tidak ditemukan di folder utama aplikasi."
        )
    return YOLO(jalur_model)


def proses_gambar_input(file_gambar) -> Image.Image:
    """
    Membuka gambar dari upload/kamera, memperbaiki orientasi EXIF (foto HP),
    dan memastikan format warna adalah RGB.
    """
    gambar = Image.open(file_gambar)
    gambar = ImageOps.exif_transpose(gambar)
    gambar = gambar.convert("RGB")
    return gambar


def hitung_ringkasan(hasil_deteksi, nama_kelas: dict) -> tuple[int, pd.DataFrame]:
    """
    Menghitung total biji terdeteksi dan membuat tabel ringkasan per jenis kopi
    berisi jumlah dan rata-rata keyakinan dalam persen.
    Nama kelas dibaca langsung dari model.names.
    """
    boxes = hasil_deteksi.boxes
    if boxes is None or len(boxes) == 0:
        return 0, pd.DataFrame()

    # Ekstrak ID kelas dan nilai confidence
    kelas_ids = boxes.cls.cpu().numpy().astype(int)
    skor_conf = boxes.conf.cpu().numpy()

    data_deteksi = []
    for k_id, conf in zip(kelas_ids, skor_conf):
        nama_asli = nama_kelas.get(k_id, f"Kelas {k_id}")
        data_deteksi.append(
            {
                "Jenis Kopi": str(nama_asli).capitalize(),
                "Keyakinan (%)": float(conf) * 100.0,
            }
        )

    df_mentah = pd.DataFrame(data_deteksi)
    df_ringkasan = (
        df_mentah.groupby("Jenis Kopi", as_index=False)
        .agg(
            Jumlah=("Jenis Kopi", "count"),
            Rata_Rata_Keyakinan=("Keyakinan (%)", "mean"),
        )
        .rename(columns={"Rata_Rata_Keyakinan": "Rata-rata Keyakinan (%)"})
    )

    # Format angka desimal dan urutkan dari jumlah terbanyak
    df_ringkasan["Rata-rata Keyakinan (%)"] = df_ringkasan[
        "Rata-rata Keyakinan (%)"
    ].round(2)
    df_ringkasan = df_ringkasan.sort_values(
        by="Jumlah", ascending=False
    ).reset_index(drop=True)

    return len(data_deteksi), df_ringkasan


def konversi_ke_png_bytes(gambar_pil: Image.Image) -> bytes:
    """
    Mengonversi objek PIL Image menjadi bytes berformat PNG untuk tombol unduh.
    """
    buffer = io.BytesIO()
    gambar_pil.save(buffer, format="PNG")
    return buffer.getvalue()


def main():
    # Judul utama aplikasi
    st.title("☕ Deteksi Jenis Biji Kopi dengan YOLOv8")
    st.caption(
        "Tugas Besar Mata Kuliah Pengolahan Citra — Klasifikasi dan Deteksi Biji Kopi "
        "(Arabika, Liberika, dan Robusta)"
    )

    # --- SIDEBAR ---
    st.sidebar.header("⚙️ Pengaturan Deteksi")

    # 1. Pilihan mode model
    mode_terpilih = st.sidebar.radio(
        "Pilih Mode Deteksi:",
        options=list(KONFIGURASI_MODE.keys()),
        index=0,
    )
    info_mode = KONFIGURASI_MODE[mode_terpilih]

    if info_mode["tipe_alert"] == "info":
        st.sidebar.info(info_mode["catatan"])
    else:
        st.sidebar.warning(info_mode["catatan"])

    st.sidebar.markdown("---")

    # 2. Slider ambang keyakinan (confidence threshold)
    ambang_keyakinan = st.sidebar.slider(
        "Ambang Keyakinan (Confidence):",
        min_value=0.10,
        max_value=0.90,
        value=0.40,
        step=0.05,
        help=(
            "Semakin tinggi nilainya, semakin ketat model dalam menerima deteksi. "
            "Turunkan nilai ini jika biji kopi tidak terdeteksi."
        ),
    )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"**Model aktif:** `{info_mode['file_model']}`  \n"
        f"**Ukuran citra (imgsz):** `{info_mode['imgsz']} px`"
    )

    # --- TAB UTAMA ---
    tab_deteksi, tab_tentang = st.tabs(["🔍 Deteksi Biji Kopi", "ℹ️ Tentang"])

    # ================= TAB 1: DETEKSI =================
    with tab_deteksi:
        # 3. Pilihan sumber gambar (Upload atau Kamera)
        sumber_gambar = st.radio(
            "Pilih sumber gambar:",
            options=["Upload Gambar", "Kamera"],
            horizontal=True,
        )

        file_gambar = None
        if sumber_gambar == "Upload Gambar":
            file_gambar = st.file_uploader(
                "Unggah foto biji kopi (JPG, JPEG, atau PNG):",
                type=["jpg", "jpeg", "png"],
            )
        else:
            file_gambar = st.camera_input(
                "Ambil foto biji kopi menggunakan kamera:"
            )

        if file_gambar is not None:
            # Muat model sesuai mode terpilih
            try:
                model = muat_model(info_mode["file_model"])
            except FileNotFoundError as e:
                st.error(f"❌ {e}")
                st.stop()
            except Exception as e:
                st.error(f"❌ Gagal memuat model: {e}")
                st.stop()

            # Pra-pemrosesan gambar (koreksi orientasi HP & konversi RGB)
            img_rgb = proses_gambar_input(file_gambar)

            # Ultralytics menganggap array numpy berformat BGR, jadi balik channel RGB -> BGR
            img_bgr = np.array(img_rgb)[:, :, ::-1]

            # Proses inferensi dengan indikator loading
            with st.spinner("Sedang mendeteksi biji kopi, mohon tunggu..."):
                daftar_hasil = model.predict(
                    source=img_bgr,
                    conf=ambang_keyakinan,
                    imgsz=info_mode["imgsz"],
                    device="cpu",
                    verbose=False,
                )
                hasil = daftar_hasil[0]

                # Gambar kotak & label (output berformat BGR), balik lagi ke RGB untuk Streamlit
                plot_bgr = hasil.plot()
                plot_rgb = plot_bgr[:, :, ::-1]
                img_hasil_pil = Image.fromarray(plot_rgb)

                # Hitung ringkasan menggunakan nama kelas asli dari model.names
                total_biji, df_ringkasan = hitung_ringkasan(hasil, model.names)

            st.markdown("---")

            # 4. Layout hasil: Kolom kiri (gambar), Kolom kanan (ringkasan)
            kolom_kiri, kolom_kanan = st.columns([3, 2], gap="large")

            with kolom_kiri:
                st.subheader("Hasil Deteksi")
                st.image(
                    img_hasil_pil,
                    caption=f"Output Deteksi ({mode_terpilih})",
                    use_container_width=True,
                )

                # 6. Tombol unduh gambar hasil deteksi sebagai PNG
                png_bytes = konversi_ke_png_bytes(img_hasil_pil)
                st.download_button(
                    label="⬇️ Unduh Gambar Hasil (PNG)",
                    data=png_bytes,
                    file_name="hasil_deteksi_kopi.png",
                    mime="image/png",
                    use_container_width=True,
                )

            with kolom_kanan:
                st.subheader("Ringkasan Deteksi")
                st.metric(label="Total Biji Terdeteksi", value=total_biji)

                # 5. Peringatan jika tidak ada biji terdeteksi
                if total_biji == 0:
                    st.warning(
                        "Tidak ada biji kopi yang terdeteksi pada gambar ini. "
                        "Coba **turunkan ambang keyakinan** di sidebar atau "
                        "gunakan foto dengan **latar belakang polos** dan pencahayaan cukup."
                    )
                else:
                    st.markdown("**Rincian per Jenis Kopi:**")
                    st.dataframe(
                        df_ringkasan,
                        use_container_width=True,
                        hide_index=True,
                    )
        else:
            st.info(
                "Silakan unggah gambar atau ambil foto melalui kamera untuk memulai deteksi."
            )

    # ================= TAB 2: TENTANG =================
    with tab_tentang:
        st.header("Tentang Aplikasi")
        st.write(
            "Aplikasi web ini dikembangkan sebagai **Tugas Besar Mata Kuliah Pengolahan Citra** "
            "untuk mendeteksi dan mengklasifikasikan jenis biji kopi **Arabika**, **Liberika**, "
            "dan **Robusta** menggunakan arsitektur **YOLOv8s** dari library *Ultralytics*."
        )

        st.subheader("Performa Model")
        kolom_m1, kolom_m2 = st.columns(2)

        with kolom_m1:
            st.markdown("### Model Utama (`best_utama.pt`)")
            st.markdown(
                """
                - **Fungsi:** Deteksi satu biji kopi per foto
                - **Arsitektur:** YOLOv8s (`imgsz = 640`)
                - **Akurasi per kelas:** 100% pada data uji dan 96,8% pada data validasi
                - **mAP50:** 1,0
                """
            )

        with kolom_m2:
            st.markdown("### Model Eksperimental (`best_campur.pt`)")
            st.markdown(
                """
                - **Fungsi:** Deteksi banyak biji kopi sekaligus per foto
                - **Arsitektur:** YOLOv8s (`imgsz = 960`)
                - **Akurasi jenis:** Sekitar 68% pada uji internal
                - **mAP50:** Sekitar 0,74
                """
            )

        st.info(
            "**Catatan Penting:** Hasil deteksi dapat berbeda jika latar belakang, "
            "pencahayaan, sudut pengambilan gambar, atau kamera yang digunakan berbeda "
            "dari karakteristik data latih."
        )


if __name__ == "__main__":
    main()