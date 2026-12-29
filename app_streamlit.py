"""app_streamlit.py - Antarmuka Web Interaktif Streamlit untuk Model Pemisahan Objek dan Background.

Berdasarkan Proposal Penelitian:
"Pemisahan Objek dari Background pada Citra Dokumen Menggunakan Adaptive Thresholding
dan Operasi Morfologi" (Kelompok 13 - Universitas Bumigora).

Fokus Sistem:
  1. Murni memisahkan objek (foreground) dari background dokumen.
  2. Menandai batas region objek menggunakan bounding box (tanpa klasifikasi jenis objek).
  3. Menguji citra dokumen secara interaktif (upload baru, kamera, koleksi data uji).
  4. Manajemen data testing baru (penyimpanan permanen di data_uji_baru/).
  5. Pengujian batch massal dan ekspor laporan metrik evaluasi.
"""

from __future__ import annotations

import io
import os
import shutil
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

# Pastikan direktori saat ini masuk ke sys.path
AKAR_DIR = os.path.dirname(os.path.abspath(__file__))
if AKAR_DIR not in sys.path:
    sys.path.insert(0, AKAR_DIR)

import importlib
import model_dokumen
importlib.reload(model_dokumen)
from model_dokumen import DocumentSegmentationModel, PipelineResult

# Konfigurasi Folder Data Uji Baru dan Keluaran
FOLDER_DATA_UJI = os.path.join(AKAR_DIR, "data_uji_baru")
FOLDER_HASIL = os.path.join(AKAR_DIR, "Hasil_Model")
os.makedirs(FOLDER_DATA_UJI, exist_ok=True)
os.makedirs(FOLDER_HASIL, exist_ok=True)

# -----------------------------------------------------------------------------
# Konfigurasi Halaman Streamlit
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Pemisahan Objek Dokumen — Kelompok 13",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling CSS
st.markdown(
    """
    <style>
    .main-title {
        font-size: 24px;
        font-weight: 700;
        margin-bottom: 4px;
        color: #1E293B;
    }
    .sub-title {
        font-size: 14px;
        color: #64748B;
        margin-bottom: 20px;
    }
    .metric-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 12px 16px;
        text-align: center;
    }
    .metric-val {
        font-size: 22px;
        font-weight: 700;
        color: #0F172A;
    }
    .metric-lbl {
        font-size: 12px;
        color: #64748B;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =============================================================================
# Parameter Global Terpadu (Fixed Hyperparameters)
# Ditetapkan secara global sesuai metodologi Bab III Mini Proposal
# =============================================================================
BLOCK_SIZE = 35         # Ukuran lingkungan lokal adaptive thresholding
C_CONSTANT = 10.0       # Konstanta pengurang ambang lokal
GAUSSIAN_KERNEL = 5     # Kernel filter Gaussian blur (5x5)
MORPH_OPEN_K = 3        # Kernel opening penghilang bintik derau latar (3x3)
MORPH_CLOSE_H = 13      # Kernel closing horizontal perapat baris kata (13x1)
MORPH_CLOSE_V = 7       # Kernel closing vertikal penyatu blok objek (1x7)
MIN_REGION_AREA = 150   # Batas luas minimum bounding box objek (150 px)

# -----------------------------------------------------------------------------
# Sidebar: Parameter Global & Profil Kelompok
# -----------------------------------------------------------------------------
st.sidebar.title("📄 Segmentasi Dokumen")
st.sidebar.markdown("**Kelompok 13 — Pengolahan Citra**")
st.sidebar.caption("Pemisahan Objek dari Background")

st.sidebar.markdown("---")
st.sidebar.subheader("🔒 Parameter Global (Terkunci)")
st.sidebar.info(
    "Semua hyperparameter telah **ditetapkan secara global (default optimal)** "
    "mengikuti rancangan metodologi Bab III proposal penelitian:"
)

st.sidebar.markdown(
    f"""
    * **Gaussian Blur**: `{GAUSSIAN_KERNEL}x{GAUSSIAN_KERNEL}`
    * **Adaptive Block Size**: `{BLOCK_SIZE}x{BLOCK_SIZE}`
    * **Adaptive Constant (C)**: `{C_CONSTANT}`
    * **Opening Kernel**: `{MORPH_OPEN_K}x{MORPH_OPEN_K}`
    * **Closing Horizontal**: `{MORPH_CLOSE_H}x1`
    * **Closing Vertikal**: `1x{MORPH_CLOSE_V}`
    * **Min Area Bounding Box**: `{MIN_REGION_AREA} px`
    """
)

# Inisialisasi Model dengan parameter global tetap
model = DocumentSegmentationModel(
    block_size=BLOCK_SIZE,
    c_constant=C_CONSTANT,
    gaussian_kernel=GAUSSIAN_KERNEL,
    morph_open_k=MORPH_OPEN_K,
    morph_close_h=MORPH_CLOSE_H,
    morph_close_v=MORPH_CLOSE_V,
    min_region_area=MIN_REGION_AREA,
)


def to_image_bytes(img_array: np.ndarray, is_bgr: bool = True) -> bytes:
    """Konversi numpy array gambar ke format bytes PNG."""
    if is_bgr:
        rgb = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
    else:
        rgb = img_array
    pil_img = Image.fromarray(rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


# -----------------------------------------------------------------------------
# Main Interface: Header & Tabs
# -----------------------------------------------------------------------------
st.markdown('<div class="main-title">Pemisahan Objek dari Background pada Citra Dokumen</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Sistem Pemrosesan Citra Dokumen Klasik Menggunakan Adaptive Thresholding, '
    'Operasi Morfologi Terarah, dan Penandaan Bounding Box Objek.</div>',
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs([
    "🔍 Uji Citra & Visualisasi",
    "📤 Tambah Data Testing Baru",
    "📊 Uji Batch & Evaluasi Massal",
])

# =============================================================================
# TAB 1: Uji Citra & Visualisasi Interaktif
# =============================================================================
with tab1:
    col_input1, col_input2 = st.columns([1, 2])

    with col_input1:
        st.subheader("Sumber Citra Uji")
        pilihan_sumber = st.radio(
            "Pilih Metode Masukan:",
            ["Pilih dari Koleksi Data Uji", "Unggah Citra Langsung", "Gunakan Kamera"],
            index=0,
        )

        citra_uji_bgr = None
        nama_berkas_aktif = "citra_uji"

        if pilihan_sumber == "Pilih dari Koleksi Data Uji":
            berkas_tersedia = sorted(os.listdir(FOLDER_DATA_UJI))
            berkas_gambar = [f for f in berkas_tersedia if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
            if berkas_gambar:
                pilihan_file = st.selectbox("Pilih berkas dari folder data_uji_baru:", berkas_gambar)
                path_lengkap = os.path.join(FOLDER_DATA_UJI, pilihan_file)
                citra_uji_bgr = cv2.imread(path_lengkap)
                nama_berkas_aktif = pilihan_file
            else:
                st.info("Belum ada citra di folder data_uji_baru. Silakan unggah pada Tab 2.")

        elif pilihan_sumber == "Unggah Citra Langsung":
            file_unggah = st.file_uploader(
                "Pilih berkas dokumen (JPG, PNG, JPEG):",
                type=["jpg", "jpeg", "png", "bmp"],
                key="uploader_tab1",
            )
            if file_unggah is not None:
                file_bytes = np.asarray(bytearray(file_unggah.read()), dtype=np.uint8)
                citra_uji_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                nama_berkas_aktif = file_unggah.name

                simpan_otomatis = st.checkbox("Simpan citra ini ke koleksi data uji?", value=True)
                if simpan_otomatis:
                    simpan_path = os.path.join(FOLDER_DATA_UJI, file_unggah.name)
                    if not os.path.exists(simpan_path):
                        cv2.imwrite(simpan_path, citra_uji_bgr)
                        st.success(f"Disimpan ke koleksi: `{file_unggah.name}`")

        elif pilihan_sumber == "Gunakan Kamera":
            foto_kamera = st.camera_input("Ambil foto dokumen langsung dari kamera:")
            if foto_kamera is not None:
                bytes_data = np.asarray(bytearray(foto_kamera.read()), dtype=np.uint8)
                citra_uji_bgr = cv2.imdecode(bytes_data, cv2.IMREAD_COLOR)
                nama_berkas_aktif = f"kamera_{int(time.time())}.jpg"

        if citra_uji_bgr is not None:
            st.caption(f"Dimensi: **{citra_uji_bgr.shape[1]}x{citra_uji_bgr.shape[0]} px** | Kanal: {citra_uji_bgr.shape[2]}")

    with col_input2:
        if citra_uji_bgr is None:
            st.info("👈 Silakan pilih atau unggah citra dokumen di kolom sebelah kiri untuk memulai pemrosesan.")
        else:
            with st.spinner("Memproses pemisahan objek dari background..."):
                t_mulai = time.time()
                hasil: PipelineResult = model.process(citra_uji_bgr)
                waktu_proses = (time.time() - t_mulai) * 1000

            st.success(f"Pemisahan berhasil dalam **{waktu_proses:.1f} ms**! Ditemukan **{len(hasil.regions)}** region objek.")

            # Metric Cards
            m = hasil.metrics
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-val">{m["region_count"]}</div>'
                    f'<div class="metric-lbl">Total Objek Terdeteksi</div></div>',
                    unsafe_allow_html=True,
                )
            with m2:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-val">{m["background_cleanliness_pct"]}%</div>'
                    f'<div class="metric-lbl">Kebersihan Background</div></div>',
                    unsafe_allow_html=True,
                )
            with m3:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-val">{m["noise_reduction_pct"]}%</div>'
                    f'<div class="metric-lbl">Derau Dieliminasi</div></div>',
                    unsafe_allow_html=True,
                )
            with m4:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-val">{m["avg_ink_ratio"]:.3f}</div>'
                    f'<div class="metric-lbl">Rata-rata Densitas Tinta</div></div>',
                    unsafe_allow_html=True,
                )

    if citra_uji_bgr is not None:
        st.markdown("---")
        st.subheader("🖼️ Hasil Analisis Visual Dokumen")

        mode_tampilan = st.radio(
            "Pilih Mode Tampilan Visual:",
            [
                "📄 Efek CamScanner (Latar Putih, Teks Hitam)",
                "Komparasi Asli vs Bounding Box",
                "Detail Rinci 6 Tahap Pipeline Proposal",
            ],
            horizontal=True,
        )

        if mode_tampilan == "📄 Efek CamScanner (Latar Putih, Teks Hitam)":
            col_cs1, col_cs2, col_cs3 = st.columns(3)
            with col_cs1:
                st.image(
                    cv2.cvtColor(hasil.original_bgr, cv2.COLOR_BGR2RGB),
                    caption="1. Citra Asli Dokumen",
                    use_container_width=True,
                )
            with col_cs2:
                st.image(
                    hasil.camscanner_bw,
                    caption="2. CamScanner B/W (Latar Putih 100%, Teks Hitam)",
                    use_container_width=True,
                )
            with col_cs3:
                st.image(
                    cv2.cvtColor(hasil.camscanner_enhanced, cv2.COLOR_BGR2RGB),
                    caption="3. CamScanner Enhanced (Latar Putih, Tinta Asli)",
                    use_container_width=True,
                )

        elif mode_tampilan == "Komparasi Asli vs Bounding Box":
            col_v1, col_v2 = st.columns(2)
            with col_v1:
                st.image(
                    cv2.cvtColor(hasil.original_bgr, cv2.COLOR_BGR2RGB),
                    caption="Citra Asli Dokumen",
                    use_container_width=True,
                )
            with col_v2:
                st.image(
                    cv2.cvtColor(hasil.annotated_image, cv2.COLOR_BGR2RGB),
                    caption=f"Hasil Penandaan Objek ({len(hasil.regions)} region)",
                    use_container_width=True,
                )

        else:
            row1_col1, row1_col2, row1_col3 = st.columns(3)
            with row1_col1:
                st.image(cv2.cvtColor(hasil.original_bgr, cv2.COLOR_BGR2RGB), caption="1. Citra Asli Dokumen", use_container_width=True)
            with row1_col2:
                st.image(hasil.denoised, caption="2. Preprocessing (Grayscale + Blur)", use_container_width=True)
            with row1_col3:
                st.image(hasil.binary_mask, caption="3. Adaptive Thresholding (Pemisahan Latar)", use_container_width=True)

            row2_col1, row2_col2, row2_col3 = st.columns(3)
            with row2_col1:
                st.image(hasil.cleaned_mask, caption="4. Opening (Pembersihan Bintik Derau)", use_container_width=True)
            with row2_col2:
                st.image(hasil.camscanner_bw, caption="5. Hasil CamScanner (Latar Putih, Teks Hitam)", use_container_width=True)
            with row2_col3:
                st.image(cv2.cvtColor(hasil.annotated_image, cv2.COLOR_BGR2RGB), caption="6. Penandaan Bounding Box Objek", use_container_width=True)

        # Bagian Ekspor dan Unduhan
        st.markdown("---")
        st.subheader("💾 Unduh Hasil Pemrosesan")
        d_col1, d_col2, d_col3, d_col4 = st.columns(4)

        with d_col1:
            st.download_button(
                label="📥 Unduh CamScanner B/W (PNG)",
                data=to_image_bytes(hasil.camscanner_bw, is_bgr=False),
                file_name=f"camscanner_bw_{nama_berkas_aktif}.png",
                mime="image/png",
                use_container_width=True,
            )

        with d_col2:
            st.download_button(
                label="📥 Unduh Citra Bounding Box (PNG)",
                data=to_image_bytes(hasil.annotated_image, is_bgr=True),
                file_name=f"bounding_box_{nama_berkas_aktif}.png",
                mime="image/png",
                use_container_width=True,
            )

        with d_col2:
            st.download_button(
                label="📥 Unduh Mask Biner Bersih (PNG)",
                data=to_image_bytes(hasil.cleaned_mask, is_bgr=False),
                file_name=f"mask_biner_{nama_berkas_aktif}.png",
                mime="image/png",
                use_container_width=True,
            )

        with d_col3:
            lap_path = os.path.join(FOLDER_HASIL, f"laporan_{nama_berkas_aktif}.png")
            model.save_visual_report(hasil, lap_path)
            with open(lap_path, "rb") as fh:
                laporan_bytes = fh.read()
            st.download_button(
                label="📥 Unduh Laporan 6-Panel (PNG)",
                data=laporan_bytes,
                file_name=f"laporan_6panel_{nama_berkas_aktif}.png",
                mime="image/png",
                use_container_width=True,
            )

        with d_col4:
            data_reg = []
            for r in hasil.regions:
                x, y, w, h = r.bbox
                data_reg.append({
                    "Region_ID": r.region_id,
                    "X": x,
                    "Y": y,
                    "Width": w,
                    "Height": h,
                    "Area_px": int(r.area),
                    "Aspect_Ratio": round(r.aspect_ratio, 2),
                    "Ink_Density": round(r.ink_ratio, 4),
                })
            df_reg = pd.DataFrame(data_reg)
            csv_buf = io.StringIO()
            df_reg.to_csv(csv_buf, index=False)
            st.download_button(
                label="📥 Unduh Data Region (CSV)",
                data=csv_buf.getvalue(),
                file_name=f"region_data_{nama_berkas_aktif}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        # Tabel Data Region
        with st.expander(f"📋 Rincian Koordinat & Karakteristik {len(hasil.regions)} Objek", expanded=False):
            st.dataframe(df_reg, use_container_width=True)


# =============================================================================
# TAB 2: Tambah Data Testing Baru
# =============================================================================
with tab2:
    st.subheader("📤 Tambahkan Citra Dokumen Baru untuk Pengujian")
    st.markdown(
        "Unggah berkas citra dokumen baru (foto buku pelajaran, pindaian formulir, dokumen berbayang) "
        "agar tersimpan di koleksi pengujian (`data_uji_baru/`)."
    )

    tambah_col1, tambah_col2 = st.columns([1, 1])

    with tambah_col1:
        unggah_banyak = st.file_uploader(
            "Unggah Satu atau Beberapa Citra Sekaligus:",
            type=["jpg", "jpeg", "png", "bmp", "tiff"],
            accept_multiple_files=True,
            key="uploader_tab2",
        )

        keterangan_tambahan = st.text_input(
            "Prefix Nama Dokumen (Opsional):",
            placeholder="contoh: buku_pelajaran, modul_prak",
        )

        if st.button("💾 Simpan ke Koleksi Data Uji", type="primary"):
            if not unggah_banyak:
                st.warning("Pilih setidaknya satu berkas untuk disimpan.")
            else:
                tersimpan = 0
                for f in unggah_banyak:
                    nama_bersih = f.name.replace(" ", "_")
                    if keterangan_tambahan.strip():
                        nama_simpan = f"{keterangan_tambahan.strip()}_{nama_bersih}"
                    else:
                        nama_simpan = nama_bersih

                    tujuan = os.path.join(FOLDER_DATA_UJI, nama_simpan)
                    with open(tujuan, "wb") as out:
                        out.write(f.getbuffer())
                    tersimpan += 1
                st.success(f"Berhasil menyimpan **{tersimpan}** berkas baru ke `{FOLDER_DATA_UJI}`!")
                st.rerun()

    with tambah_col2:
        st.subheader("📂 Koleksi Berkas Uji Saat Ini")
        semua_uji = sorted(os.listdir(FOLDER_DATA_UJI))
        gambar_uji = [f for f in semua_uji if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]

        st.caption(f"Total tersimpan: **{len(gambar_uji)}** citra pengujian.")

        if gambar_uji:
            daftar_tabel = []
            for idx, nama in enumerate(gambar_uji, start=1):
                p = os.path.join(FOLDER_DATA_UJI, nama)
                ukuran_kb = os.path.getsize(p) / 1024.0
                daftar_tabel.append({
                    "No": idx,
                    "Nama Berkas": nama,
                    "Ukuran": f"{ukuran_kb:.1f} KB",
                })
            st.dataframe(pd.DataFrame(daftar_tabel), use_container_width=True, height=250)

            berkas_hapus = st.selectbox("Pilih berkas untuk dihapus dari koleksi:", ["-- Pilih Berkas --"] + gambar_uji)
            if st.button("🗑️ Hapus Berkas Terpilih"):
                if berkas_hapus != "-- Pilih Berkas --":
                    os.remove(os.path.join(FOLDER_DATA_UJI, berkas_hapus))
                    st.success(f"Berkas `{berkas_hapus}` telah dihapus.")
                    st.rerun()
        else:
            st.info("Koleksi data uji masih kosong.")


# =============================================================================
# TAB 3: Uji Batch & Evaluasi Massal
# =============================================================================
with tab3:
    st.subheader("📊 Evaluasi Massal (Batch Processing)")
    st.markdown(
        "Jalankan model pipeline pada seluruh kumpulan citra dokumen di folder `data_uji_baru/` secara otomatis "
        "untuk menghasilkan rekapitulasi kuantitatif kebersihan background dan deteksi objek."
    )

    berkas_batch = sorted(
        [f for f in os.listdir(FOLDER_DATA_UJI) if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
    )

    if not berkas_batch:
        st.warning("Belum ada citra di koleksi data uji. Tambahkan berkas pada Tab 2 terlebih dahulu.")
    else:
        st.write(f"Terdapat **{len(berkas_batch)}** citra siap diproses secara massal.")

        if st.button("🚀 Jalankan Evaluasi Batch Sekarang", type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()

            hasil_rekap = []
            t_awal_batch = time.time()

            for i, nama in enumerate(berkas_batch):
                status_text.text(f"Memproses ({i + 1}/{len(berkas_batch)}): {nama}...")
                path_c = os.path.join(FOLDER_DATA_UJI, nama)
                try:
                    res_c = model.process(path_c)
                    m = res_c.metrics
                    hasil_rekap.append({
                        "Nama Berkas": nama,
                        "Resolusi": f"{res_c.original_bgr.shape[1]}x{res_c.original_bgr.shape[0]}",
                        "Objek Terdeteksi": m["region_count"],
                        "Kebersihan Background (%)": m["background_cleanliness_pct"],
                        "Reduksi Derau (%)": m["noise_reduction_pct"],
                        "Derau Dibuang (px)": m["noise_removed_pixels"],
                        "Rata-rata Densitas Tinta": m["avg_ink_ratio"],
                    })
                except Exception as err:
                    hasil_rekap.append({
                        "Nama Berkas": nama,
                        "Resolusi": "Error",
                        "Objek Terdeteksi": 0,
                        "Kebersihan Background (%)": 0,
                        "Reduksi Derau (%)": 0,
                        "Derau Dibuang (px)": 0,
                        "Rata-rata Densitas Tinta": 0,
                    })
                progress_bar.progress((i + 1) / len(berkas_batch))

            durasi_total = time.time() - t_awal_batch
            status_text.success(f"Selesai! {len(berkas_batch)} citra selesai diproses dalam {durasi_total:.2f} detik.")

            df_batch = pd.DataFrame(hasil_rekap)
            st.dataframe(df_batch, use_container_width=True)

            st.markdown("#### 📈 Rangkuman Kinerja Rata-rata")
            col_b1, col_b2, col_b3 = st.columns(3)
            with col_b1:
                st.metric("Rata-rata Kebersihan Background", f"{df_batch['Kebersihan Background (%)'].mean():.2f}%")
            with col_b2:
                st.metric("Rata-rata Reduksi Derau", f"{df_batch['Reduksi Derau (%)'].mean():.2f}%")
            with col_b3:
                st.metric("Rata-rata Objek per Dokumen", f"{df_batch['Objek Terdeteksi'].mean():.1f}")

            csv_batch_buf = io.StringIO()
            df_batch.to_csv(csv_batch_buf, index=False)
            st.download_button(
                label="📥 Unduh Rekapitulasi Evaluasi Batch (CSV)",
                data=csv_batch_buf.getvalue(),
                file_name="rekapitulasi_evaluasi_dokumen_batch.csv",
                mime="text/csv",
            )
