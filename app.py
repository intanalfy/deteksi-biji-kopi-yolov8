import io
import os
import base64
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

# Konfigurasi halaman Streamlit (harus menjadi perintah Streamlit pertama)
st.set_page_config(
    page_title="KopiVision AI • Deteksi Biji Kopi YOLOv8",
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

# Data 3 anggota tim pengembang
# Jika sudah upload foto ke folder assets/, samakan nama file pada key "foto"
TIM_PENGEMBANG = [
    {
        "nama": "Intan Alifiya",
        "peran": "Ketua Kelompok",
        "npm": "23105111059",
        "status": "Mahasiswa Teknik Informatika",
        "foto": "assets/intan_alifiya.jpg",
        "inisial": "IA",
    },
    {
        "nama": "Asyifa",
        "peran": "Anggota Kelompok",
        "npm": "231051110",
        "status": "Mahasiswa Teknik Informatika",
        "foto": "assets/asyifa.jpg",
        "inisial": "AS",
    },
    {
        "nama": "Intan Fadillah",
        "peran": "Anggota Kelompok",
        "npm": "231051110",
        "status": "Mahasiswa Teknik Informatika",
        "foto": "assets/intan_fadillah.jpg",
        "inisial": "IF",
    },
]


def pasang_gaya_tampilan():
    """CSS kustom bertema specialty coffee modern & elegan."""
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

            html, body, [class*="css"] {
                font-family: 'Plus Jakarta Sans', sans-serif;
            }

            /* Latar belakang utama */
            .stApp {
                background: radial-gradient(circle at 15% 10%, #2b1d17 0%, #140e0b 48%, #0f0b09 100%);
                color: #f5ebe0;
            }

            /* Sembunyikan garis header bawaan yang mencolok */
            header[data-testid="stHeader"] {
                background: transparent;
            }

            /* Sidebar elegan */
            section[data-testid="stSidebar"] {
                background: linear-gradient(180deg, #1b130f 0%, #140e0b 100%);
                border-right: 1px solid rgba(212, 163, 115, 0.18);
            }
            section[data-testid="stSidebar"] * {
                color: #f5ebe0;
            }

            /* Hero section */
            .hero-wrapper {
                background: linear-gradient(135deg, rgba(61, 39, 29, 0.92) 0%, rgba(34, 22, 17, 0.95) 60%, rgba(111, 78, 55, 0.45) 100%);
                border: 1px solid rgba(212, 163, 115, 0.30);
                border-radius: 22px;
                padding: 30px 34px;
                margin-bottom: 22px;
                box-shadow: 0 18px 40px rgba(0, 0, 0, 0.45);
            }
            .hero-pill {
                display: inline-block;
                background: rgba(212, 163, 115, 0.18);
                border: 1px solid rgba(212, 163, 115, 0.45);
                color: #f3d5b5;
                padding: 5px 14px;
                border-radius: 999px;
                font-size: 0.78rem;
                font-weight: 600;
                letter-spacing: 0.04em;
                text-transform: uppercase;
                margin-bottom: 12px;
            }
            .hero-title {
                margin: 0;
                font-size: 2.3rem;
                font-weight: 800;
                letter-spacing: -0.03em;
                background: linear-gradient(90deg, #fff8f0 0%, #e6ccb2 60%, #d4a373 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                line-height: 1.15;
            }
            .hero-desc {
                margin: 10px 0 16px 0;
                color: #e6d5c3;
                font-size: 1rem;
                max-width: 720px;
                line-height: 1.55;
            }
            .chip-row {
                display: flex;
                flex-wrap: wrap;
                gap: 8px;
            }
            .chip {
                background: rgba(255, 255, 255, 0.06);
                border: 1px solid rgba(255, 255, 255, 0.14);
                color: #f5ebe0;
                padding: 5px 12px;
                border-radius: 10px;
                font-size: 0.82rem;
                font-weight: 500;
            }

            /* Styling Tab */
            .stTabs [data-baseweb="tab-list"] {
                gap: 10px;
                background: rgba(255, 255, 255, 0.04);
                padding: 6px;
                border-radius: 14px;
                border: 1px solid rgba(212, 163, 115, 0.16);
                width: fit-content;
            }
            .stTabs [data-baseweb="tab"] {
                border-radius: 10px;
                padding: 8px 18px;
                color: #d6c3b3;
                font-weight: 600;
                border: none;
            }
            .stTabs [aria-selected="true"] {
                background: linear-gradient(135deg, #d4a373 0%, #a97142 100%) !important;
                color: #140e0b !important;
            }
            .stTabs [data-baseweb="tab-highlight"] {
                display: none;
            }

            /* Area Upload File */
            [data-testid="stFileUploader"] {
                background: rgba(255, 255, 255, 0.03);
                border: 1.5px dashed rgba(212, 163, 115, 0.45);
                border-radius: 18px;
                padding: 18px;
            }
            [data-testid="stFileUploader"]:hover {
                border-color: #d4a373;
                background: rgba(212, 163, 115, 0.06);
            }

            /* Kartu Metric */
            div[data-testid="stMetric"] {
                background: linear-gradient(135deg, rgba(212, 163, 115, 0.14) 0%, rgba(43, 29, 23, 0.7) 100%);
                border: 1px solid rgba(212, 163, 115, 0.35);
                border-radius: 16px;
                padding: 18px 20px;
                box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
            }

            /* Tombol utama */
            .stDownloadButton > button,
            .stButton > button {
                background: linear-gradient(135deg, #d4a373 0%, #9c6644 100%) !important;
                color: #140e0b !important;
                border: none !important;
                border-radius: 12px !important;
                font-weight: 700 !important;
                padding: 10px 18px !important;
                transition: transform 0.15s ease, box-shadow 0.15s ease;
            }
            .stDownloadButton > button:hover,
            .stButton > button:hover {
                transform: translateY(-2px);
                box-shadow: 0 10px 22px rgba(212, 163, 115, 0.32);
            }

            /* Kartu Tim Pengembang */
            .team-card {
                background: linear-gradient(180deg, rgba(43, 29, 23, 0.85) 0%, rgba(24, 16, 13, 0.95) 100%);
                border: 1px solid rgba(212, 163, 115, 0.26);
                border-radius: 20px;
                padding: 24px 18px;
                text-align: center;
                box-shadow: 0 12px 30px rgba(0, 0, 0, 0.35);
                margin-bottom: 14px;
            }
            .team-avatar-img {
                width: 112px;
                height: 112px;
                border-radius: 50%;
                object-fit: cover;
                border: 3px solid #d4a373;
                margin: 0 auto 14px auto;
                display: block;
                box-shadow: 0 8px 20px rgba(0, 0, 0, 0.4);
            }
            .team-avatar-fallback {
                width: 112px;
                height: 112px;
                border-radius: 50%;
                background: linear-gradient(135deg, #d4a373 0%, #6f4e37 100%);
                color: #140e0b;
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 2rem;
                font-weight: 800;
                margin: 0 auto 14px auto;
                border: 3px solid rgba(255, 248, 240, 0.35);
                box-shadow: 0 8px 20px rgba(0, 0, 0, 0.4);
            }
            .role-badge {
                display: inline-block;
                background: rgba(212, 163, 115, 0.18);
                color: #f3d5b5;
                border: 1px solid rgba(212, 163, 115, 0.4);
                padding: 3px 12px;
                border-radius: 999px;
                font-size: 0.76rem;
                font-weight: 600;
                margin-bottom: 8px;
            }
            .team-name {
                font-size: 1.18rem;
                font-weight: 700;
                color: #fff8f0;
                margin: 2px 0;
            }
            .team-npm {
                font-size: 0.9rem;
                font-weight: 600;
                color: #d4a373;
                margin: 2px 0;
            }
            .team-status {
                font-size: 0.84rem;
                color: #cdb8a6;
                margin-top: 4px;
            }

            /* Kartu info model */
            .info-panel {
                background: rgba(255, 255, 255, 0.04);
                border: 1px solid rgba(212, 163, 115, 0.22);
                border-radius: 16px;
                padding: 18px 20px;
                margin-bottom: 12px;
            }

            /* Footer */
            .app-footer {
                text-align: center;
                color: #9e8875;
                font-size: 0.82rem;
                margin-top: 28px;
                padding-top: 14px;
                border-top: 1px solid rgba(212, 163, 115, 0.15);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def gambar_ke_base64(jalur_foto: str) -> str | None:
    """Membaca foto (dengan koreksi EXIF) dan mengubah ke base64 agar rapi dalam kartu bulat."""
    if not jalur_foto or not os.path.exists(jalur_foto):
        return None
    try:
        img = Image.open(jalur_foto)
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((320, 320))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception:
        return None


def tampilkan_kartu_tim(anggota: dict):
    """Menampilkan kartu anggota tim dengan foto bulat elegan atau avatar inisial."""
    b64 = gambar_ke_base64(anggota.get("foto", ""))
    if b64:
        avatar_html = f'<img src="data:image/jpeg;base64,{b64}" class="team-avatar-img" alt="{anggota["nama"]}">'
    else:
        avatar_html = f'<div class="team-avatar-fallback">{anggota.get("inisial", "KP")}</div>'

    st.markdown(
        f"""
        <div class="team-card">
            {avatar_html}
            <div class="role-badge">{anggota["peran"]}</div>
            <div class="team-name">{anggota["nama"]}</div>
            <div class="team-npm">NPM {anggota["npm"]}</div>
            <div class="team-status">{anggota["status"]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def muat_model(jalur_model: str) -> YOLO:
    if not os.path.exists(jalur_model):
        raise FileNotFoundError(
            f"File model '{jalur_model}' tidak ditemukan di folder utama aplikasi."
        )
    return YOLO(jalur_model)


def proses_gambar_input(file_gambar) -> Image.Image:
    gambar = Image.open(file_gambar)
    gambar = ImageOps.exif_transpose(gambar)
    return gambar.convert("RGB")


def hitung_ringkasan(hasil_deteksi, nama_kelas: dict) -> tuple[int, pd.DataFrame]:
    boxes = hasil_deteksi.boxes
    if boxes is None or len(boxes) == 0:
        return 0, pd.DataFrame()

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
    df_ringkasan["Rata-rata Keyakinan (%)"] = df_ringkasan[
        "Rata-rata Keyakinan (%)"
    ].round(2)
    df_ringkasan = df_ringkasan.sort_values(
        by="Jumlah", ascending=False
    ).reset_index(drop=True)
    return len(data_deteksi), df_ringkasan


def konversi_ke_png_bytes(gambar_pil: Image.Image) -> bytes:
    buffer = io.BytesIO()
    gambar_pil.save(buffer, format="PNG")
    return buffer.getvalue()


def main():
    pasang_gaya_tampilan()

    # Hero Section
    st.markdown(
        """
        <div class="hero-wrapper">
            <div class="hero-pill">Tugas Besar Pengolahan Citra • YOLOv8s</div>
            <h1 class="hero-title">☕ KopiVision AI — Deteksi Biji Kopi</h1>
            <p class="hero-desc">
                Sistem klasifikasi dan deteksi otomatis biji kopi <strong>Arabika</strong>,
                <strong>Liberika</strong>, dan <strong>Robusta</strong> berbasis web
                menggunakan arsitektur <em>deep learning</em> YOLOv8s.
            </p>
            <div class="chip-row">
                <span class="chip">🎯 3 Kelas: Arabika • Liberika • Robusta</span>
                <span class="chip">⚡ CPU Inference Real-time</span>
                <span class="chip">📱 Mendukung Kamera HP</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar
    st.sidebar.markdown("## ⚙️ Pengaturan Deteksi")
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
    ambang_keyakinan = st.sidebar.slider(
        "Ambang Keyakinan (Confidence):",
        min_value=0.10,
        max_value=0.90,
        value=0.40,
        step=0.05,
        help="Turunkan nilai jika biji kopi tidak terdeteksi, naikkan agar deteksi lebih ketat.",
    )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"**Model aktif:** `{info_mode['file_model']}`  \n"
        f"**Ukuran citra (imgsz):** `{info_mode['imgsz']} px`"
    )

    st.sidebar.markdown("---")
    st.sidebar.caption("**Tim Pengembang:**")
    for anggota in TIM_PENGEMBANG:
        st.sidebar.caption(f"• **{anggota['nama']}** ({anggota['peran']})")

    # Tab Utama
    tab_deteksi, tab_tim, tab_tentang = st.tabs(
        ["🔍 Deteksi Biji Kopi", "👥 Tim Pengembang", "ℹ️ Tentang Model"]
    )

    # ================= TAB 1: DETEKSI =================
    with tab_deteksi:
        sumber_gambar = st.radio(
            "Pilih sumber gambar:",
            options=["Upload Gambar", "Kamera"],
            horizontal=True,
        )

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
            try:
                model = muat_model(info_mode["file_model"])
            except Exception as e:
                st.error(f"❌ Gagal memuat model: {e}")
                st.stop()

            img_rgb = proses_gambar_input(file_gambar)
            img_bgr = np.array(img_rgb)[:, :, ::-1]

            with st.spinner("Sedang menganalisis biji kopi, mohon tunggu..."):
                hasil = model.predict(
                    source=img_bgr,
                    conf=ambang_keyakinan,
                    imgsz=info_mode["imgsz"],
                    device="cpu",
                    verbose=False,
                )[0]

                plot_rgb = hasil.plot()[:, :, ::-1]
                img_hasil_pil = Image.fromarray(plot_rgb)
                total_biji, df_ringkasan = hitung_ringkasan(hasil, model.names)

            st.markdown("---")
            kolom_kiri, kolom_kanan = st.columns([3, 2], gap="large")

            with kolom_kiri:
                st.subheader("Hasil Deteksi")
                st.image(
                    img_hasil_pil,
                    caption=f"Output Deteksi • {mode_terpilih}",
                    use_container_width=True,
                )
                st.download_button(
                    label="⬇️ Unduh Gambar Hasil (PNG)",
                    data=konversi_ke_png_bytes(img_hasil_pil),
                    file_name="hasil_deteksi_kopi.png",
                    mime="image/png",
                    use_container_width=True,
                )

            with kolom_kanan:
                st.subheader("Ringkasan Deteksi")
                st.metric(label="Total Biji Terdeteksi", value=total_biji)

                if total_biji == 0:
                    st.warning(
                        "Tidak ada biji kopi yang terdeteksi. Coba **turunkan ambang keyakinan** "
                        "di sidebar atau gunakan foto dengan **latar belakang polos**."
                    )
                else:
                    st.markdown("**Rincian per Jenis Kopi:**")
                    st.dataframe(
                        df_ringkasan,
                        use_container_width=True,
                        hide_index=True,
                    )
                    st.markdown("**Distribusi Jumlah:**")
                    st.bar_chart(
                        df_ringkasan.set_index("Jenis Kopi")["Jumlah"],
                        color="#d4a373",
                    )
        else:
            st.info(
                "📸 Unggah foto biji kopi atau gunakan kamera di atas untuk mulai mendeteksi."
            )

    # ================= TAB 2: TIM PENGEMBANG =================
    with tab_tim:
        st.subheader("👥 Tim Pengembang")
        st.caption(
            "Tugas Besar Mata Kuliah Pengolahan Citra — Deteksi Jenis Biji Kopi dengan YOLOv8"
        )
        st.markdown("")
        kolom_tim = st.columns(3, gap="large")
        for col, anggota in zip(kolom_tim, TIM_PENGEMBANG):
            with col:
                tampilkan_kartu_tim(anggota)

    # ================= TAB 3: TENTANG MODEL =================
    with tab_tentang:
        st.subheader("Tentang Aplikasi & Performa Model")
        st.write(
            "Aplikasi web ini mendeteksi dan mengklasifikasikan biji kopi **Arabika**, "
            "**Liberika**, dan **Robusta** menggunakan arsitektur **YOLOv8s** dari *Ultralytics*."
        )
        k1, k2 = st.columns(2, gap="large")
        with k1:
            st.markdown(
                """
                <div class="info-panel">
                    <h4>Model Utama (<code>best_utama.pt</code>)</h4>
                    <ul>
                        <li><b>Fungsi:</b> Deteksi satu biji kopi per foto</li>
                        <li><b>Arsitektur:</b> YOLOv8s (<code>imgsz = 640</code>)</li>
                        <li><b>Akurasi per kelas:</b> 100% uji, 96,8% validasi</li>
                        <li><b>mAP50:</b> 1,0</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                """
                <div class="info-panel">
                    <h4>Model Eksperimental (<code>best_campur.pt</code>)</h4>
                    <ul>
                        <li><b>Fungsi:</b> Deteksi banyak biji kopi sekaligus</li>
                        <li><b>Arsitektur:</b> YOLOv8s (<code>imgsz = 960</code>)</li>
                        <li><b>Akurasi jenis:</b> Sekitar 68% uji internal</li>
                        <li><b>mAP50:</b> Sekitar 0,74</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        '<div class="app-footer">KopiVision AI • Dikembangkan oleh Intan Alifiya, Asyifa & Intan Fadillah • YOLOv8 & Streamlit</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()