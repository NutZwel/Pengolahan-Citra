"""model_dokumen.py - Model Pipeline Pemisahan Objek dan Background Citra Dokumen.

Dibuat berdasarkan:
Proposal Penelitian Pengolahan Citra:
"Pemisahan Objek dari Background pada Citra Dokumen Menggunakan Adaptive Thresholding
dan Operasi Morfologi" (Kelompok 13 - Universitas Bumigora).

Fokus Penelitian:
  Murni pemisahan objek (foreground/tinta) dari background (latar kertas) dan
  penandaan wilayah objek dengan bounding box, TANPA klasifikasi/clustering jenis
  elemen dokumen (judul, teks, tabel, gambar).

Alur Pemrosesan:
  1. Input & Praproses (Grayscale + Gaussian Denoising)
  2. Binarisasi Adaptif (Adaptive Gaussian Thresholding - pemisahan foreground & background)
  3. Operasi Morfologi (Opening untuk pembersihan derau + Closing terarah untuk penyatuan blok objek)
  4. Deteksi Region Kontur & Bounding Box (Penandaan lokasi objek tanpa klasifikasi kelas)
  5. Evaluasi Kuantitatif Pemisahan (Kebersihan background, reduksi derau, densitas tinta)
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class DocumentRegion:
    """Representasi satu region objek yang terdeteksi pada citra dokumen."""
    region_id: int
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    area: float
    aspect_ratio: float
    ink_ratio: float
    label: str = "Objek"
    extra_features: Dict[str, float] = field(default_factory=dict)


@dataclass
class PipelineResult:
    """Hasil pemrosesan lengkap citra dokumen."""
    image_path: Optional[str]
    original_bgr: np.ndarray
    gray: np.ndarray
    denoised: np.ndarray
    binary_mask: np.ndarray        # Foreground tinta (255 = objek, 0 = latar)
    cleaned_mask: np.ndarray       # Hasil setelah operasi morfologi opening
    block_mask: np.ndarray         # Mask pengelompokan blok objek (closing)
    camscanner_bw: np.ndarray      # Latar putih murni (255), teks hitam pekat (0)
    camscanner_enhanced: np.ndarray # Latar putih murni (255), tinta asli dipertajam
    regions: List[DocumentRegion]
    annotated_image: np.ndarray
    metrics: Dict[str, Union[float, int]]


class DocumentSegmentationModel:
    """Model Pipeline untuk pemisahan objek dari background dan penandaan region."""

    def __init__(
        self,
        block_size: int = 35,
        c_constant: float = 10.0,
        gaussian_kernel: int = 5,
        morph_open_k: int = 3,
        morph_close_h: int = 13,
        morph_close_v: int = 7,
        min_region_area: int = 150,
    ):
        """Inisialisasi hyperparameter model sesuai Bab 3.6 Mini Proposal.

        Parameters
        ----------
        block_size : int
            Ukuran lingkungan lokal adaptive thresholding (wajib ganjil).
        c_constant : float
            Konstanta pengurang pada adaptive thresholding.
        gaussian_kernel : int
            Ukuran kernel Gaussian blur untuk peredaman derau.
        morph_open_k : int
            Ukuran kernel opening untuk menghapus bintik derau di latar belakang.
        morph_close_h : int
            Ukuran closing horizontal untuk menghubungkan karakter dalam 1 baris.
        morph_close_v : int
            Ukuran closing vertikal untuk menghubungkan baris dalam 1 paragraf.
        min_region_area : int
            Batas luas piksel minimum untuk mengeliminasi komponen kecil (artefak derau).
        """
        self.block_size = block_size if block_size % 2 == 1 else block_size + 1
        self.c_constant = float(c_constant)
        self.gaussian_kernel = gaussian_kernel if gaussian_kernel % 2 == 1 else gaussian_kernel + 1
        self.morph_open_k = morph_open_k
        self.morph_close_h = morph_close_h
        self.morph_close_v = morph_close_v
        self.min_region_area = min_region_area

    # --------------------------------------------------------------------------
    # 1. Praproses (Preprocessing)
    # --------------------------------------------------------------------------
    def preprocess(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Konversi citra ke grayscale dan reduksi derau memakai Gaussian Blur."""
        if img_bgr.ndim == 3:
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        else:
            gray = img_bgr.copy()

        denoised = cv2.GaussianBlur(gray, (self.gaussian_kernel, self.gaussian_kernel), 0)
        return gray, denoised

    # --------------------------------------------------------------------------
    # 2. Binarisasi dan Pemisahan Background (Adaptive Thresholding)
    # --------------------------------------------------------------------------
    def adaptive_binarize(self, denoised_gray: np.ndarray) -> np.ndarray:
        """Pemisahan foreground (objek bernilai 255) dari background (0).

        Menggunakan Adaptive Gaussian Thresholding untuk menangani variasi
        pencahayaan yang tidak merata atau bayangan pada citra dokumen.
        """
        binary_mask = cv2.adaptiveThreshold(
            denoised_gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            self.block_size,
            self.c_constant,
        )
        return binary_mask

    # --------------------------------------------------------------------------
    # 3. Operasi Morfologi (Morphological Operations)
    # --------------------------------------------------------------------------
    def apply_morphology(self, binary_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Menghilangkan bintik derau (Opening) dan menggabungkan teks menjadi blok (Closing).

        Returns
        -------
        cleaned_mask : np.ndarray
            Mask tinta bersih tanpa bintik derau latar.
        block_mask : np.ndarray
            Mask blok struktural untuk mempermudah deteksi region objek dokumen.
        """
        # Step A: Opening untuk menghapus derau bintik (salt & pepper) di area background
        k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (self.morph_open_k, self.morph_open_k))
        cleaned_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, k_open)

        # Step B: Closing horizontal untuk menyatukan karakter dalam satu baris
        k_close_h = cv2.getStructuringElement(cv2.MORPH_RECT, (self.morph_close_h, 1))
        mask_h = cv2.morphologyEx(cleaned_mask, cv2.MORPH_CLOSE, k_close_h)

        # Step C: Closing vertikal untuk menyatukan baris menjadi blok utuh
        k_close_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, self.morph_close_v))
        block_mask = cv2.morphologyEx(mask_h, cv2.MORPH_CLOSE, k_close_v)

        return cleaned_mask, block_mask

    # --------------------------------------------------------------------------
    # 4. Deteksi Region dan Kontur (Region & Contour Detection)
    # --------------------------------------------------------------------------
    def detect_regions(
        self,
        block_mask: np.ndarray,
        cleaned_mask: np.ndarray,
    ) -> List[DocumentRegion]:
        """Mendeteksi batas luar kontur objek dan menandai bounding box tanpa klasifikasi jenis objek."""
        contours, _ = cv2.findContours(block_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        raw_regions: List[Tuple[int, int, int, int, float, float, float]] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            bbox_area = float(w * h)

            if bbox_area < self.min_region_area:
                continue

            sub_tinta = cleaned_mask[y:y + h, x:x + w]
            ink_pixels = float((sub_tinta > 0).sum())
            ink_ratio = ink_pixels / max(bbox_area, 1.0)
            aspect_ratio = float(w) / max(float(h), 1.0)

            raw_regions.append((x, y, w, h, bbox_area, aspect_ratio, ink_ratio))

        # Urutkan region dari atas ke bawah (reading order dokumen)
        raw_regions.sort(key=lambda r: (r[1], r[0]))

        regions: List[DocumentRegion] = []
        for idx, (x, y, w, h, bbox_area, aspect_ratio, ink_ratio) in enumerate(raw_regions, start=1):
            reg = DocumentRegion(
                region_id=idx,
                bbox=(x, y, w, h),
                area=bbox_area,
                aspect_ratio=aspect_ratio,
                ink_ratio=ink_ratio,
                label="Objek",
            )
            regions.append(reg)

        return regions

    # --------------------------------------------------------------------------
    # 5. Evaluasi Kuantitatif Pemisahan Background
    # --------------------------------------------------------------------------
    def evaluate_metrics(
        self,
        binary_mask: np.ndarray,
        cleaned_mask: np.ndarray,
        regions: List[DocumentRegion],
    ) -> Dict[str, Union[float, int]]:
        """Menghitung metrik kuantitatif kebersihan latar belakang dan keutuhan foreground."""
        total_pixels = binary_mask.size
        raw_foreground = int((binary_mask > 0).sum())
        clean_foreground = int((cleaned_mask > 0).sum())

        # Noise yang berhasil dieliminasi oleh operasi morfologi
        noise_removed_pixels = raw_foreground - clean_foreground
        noise_reduction_pct = (
            float(noise_removed_pixels) / max(raw_foreground, 1) * 100.0
        )

        # Persentase latar belakang bersih
        background_cleanliness = (1.0 - (float(clean_foreground) / total_pixels)) * 100.0

        # Rata-rata densitas tinta objek terdeteksi
        avg_ink_ratio = (
            float(np.mean([r.ink_ratio for r in regions])) if regions else 0.0
        )

        return {
            "total_pixels": total_pixels,
            "region_count": len(regions),
            "raw_foreground_pixels": raw_foreground,
            "cleaned_foreground_pixels": clean_foreground,
            "noise_removed_pixels": max(0, noise_removed_pixels),
            "noise_reduction_pct": round(noise_reduction_pct, 2),
            "background_cleanliness_pct": round(background_cleanliness, 2),
            "avg_ink_ratio": round(avg_ink_ratio, 4),
        }

    # --------------------------------------------------------------------------
    # 6. Pipeline Eksekusi Lengkap (End-to-End Predict/Process)
    # --------------------------------------------------------------------------
    def process(self, input_source: Union[str, np.ndarray]) -> PipelineResult:
        """Menjalankan seluruh alur tahapan mini proposal dari input hingga output."""
        if isinstance(input_source, (str, Path)):
            path_str = str(input_source)
            if not os.path.isfile(path_str):
                raise FileNotFoundError(f"Berkas citra tidak ditemukan: {path_str}")
            img_bgr = cv2.imread(path_str)
            if img_bgr is None:
                raise ValueError(f"Gagal membaca citra dari: {path_str}")
        elif isinstance(input_source, np.ndarray):
            path_str = None
            img_bgr = input_source.copy()
        else:
            raise TypeError("input_source harus berupa path string atau numpy.ndarray")

        # Tahap 1: Preprocessing
        gray, denoised = self.preprocess(img_bgr)

        # Tahap 2: Adaptive Thresholding
        binary_mask = self.adaptive_binarize(denoised)

        # Tahap 3: Operasi Morfologi
        cleaned_mask, block_mask = self.apply_morphology(binary_mask)

        # Tahap 4: Deteksi Region Bounding Box (tanpa klasifikasi jenis)
        regions = self.detect_regions(block_mask, cleaned_mask)

        # Buat visualisasi anotasi bounding box seragam
        annotated = img_bgr.copy()
        box_color = (0, 180, 0)  # Hijau rapi seragam untuk semua objek

        for r in regions:
            x, y, w, h = r.bbox
            cv2.rectangle(annotated, (x, y), (x + w, y + h), box_color, 2)
            caption = f"#{r.region_id}"
            cv2.putText(
                annotated,
                caption,
                (x, max(15, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                box_color,
                1,
                cv2.LINE_AA,
            )

        # Tahap 5: Pembuatan Citra Dokumen Bersih (CamScanner Effect)
        # Mode B/W: Background Putih Murni (255) dan Teks Hitam Pekat (0)
        camscanner_bw = cv2.bitwise_not(cleaned_mask)

        # Mode Enhanced: Background Putih Murni (255, 255, 255) dengan Tinta Asli
        camscanner_enhanced = np.full_like(img_bgr, 255)
        camscanner_enhanced[cleaned_mask > 0] = img_bgr[cleaned_mask > 0]

        # Tahap 6: Evaluasi Metrik
        metrics = self.evaluate_metrics(binary_mask, cleaned_mask, regions)

        return PipelineResult(
            image_path=path_str,
            original_bgr=img_bgr,
            gray=gray,
            denoised=denoised,
            binary_mask=binary_mask,
            cleaned_mask=cleaned_mask,
            block_mask=block_mask,
            camscanner_bw=camscanner_bw,
            camscanner_enhanced=camscanner_enhanced,
            regions=regions,
            annotated_image=annotated,
            metrics=metrics,
        )

    # --------------------------------------------------------------------------
    # 7. Visualisasi Hasil (Matplotlib Figure Export)
    # --------------------------------------------------------------------------
    def save_visual_report(self, result: PipelineResult, output_path: str) -> str:
        """Menghasilkan gambar perbandingan multi-panel untuk laporan praktikum/proposal."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        fig, axes = plt.subplots(2, 3, figsize=(15, 11))
        fig.suptitle(
            "Pemisahan Objek dari Background pada Citra Dokumen (Adaptive Thresholding + Morfologi)",
            fontsize=13,
            fontweight="bold",
            y=0.98,
        )

        rgb_ori = cv2.cvtColor(result.original_bgr, cv2.COLOR_BGR2RGB)
        rgb_ann = cv2.cvtColor(result.annotated_image, cv2.COLOR_BGR2RGB)

        panels = [
            (axes[0, 0], rgb_ori, "1. Citra Asli Dokumen", None),
            (axes[0, 1], result.denoised, "2. Preprocessing (Grayscale + Gaussian Blur)", "gray"),
            (axes[0, 2], result.binary_mask, "3. Adaptive Thresholding (Pemisahan Latar)", "gray"),
            (axes[1, 0], result.cleaned_mask, "4. Opening (Pembersihan Derau Bintik)", "gray"),
            (axes[1, 1], result.camscanner_bw, "5. Hasil CamScanner (Latar Putih, Teks Hitam)", "gray"),
            (axes[1, 2], rgb_ann, f"6. Penandaan Bounding Box ({len(result.regions)} objek)", None),
        ]

        for ax, data, title, cmap in panels:
            if cmap:
                ax.imshow(data, cmap=cmap)
            else:
                ax.imshow(data)
            ax.set_title(title, fontsize=10, fontweight="bold", pad=6)
            ax.axis("off")

        # Keterangan metrik di bagian bawah
        m = result.metrics
        info_text = (
            f"Metrik Evaluasi:  Objek Terdeteksi = {m['region_count']}  |  "
            f"Kebersihan Background = {m['background_cleanliness_pct']}%  |  "
            f"Derau Dieliminasi = {m['noise_reduction_pct']}% ({m['noise_removed_pixels']} px)  |  "
            f"Rata-rata Densitas Tinta = {m['avg_ink_ratio']}"
        )
        fig.text(0.5, 0.02, info_text, ha="center", fontsize=10, bbox=dict(boxstyle="round,pad=0.5", facecolor="#f0f0f0", edgecolor="#ccc"))

        plt.tight_layout(rect=[0, 0.04, 1, 0.96])
        plt.savefig(output_path, dpi=180)
        plt.close(fig)
        return output_path


# --------------------------------------------------------------------------
# CLI Entrypoint untuk uji coba langsung
# --------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Jalankan model segmentasi objek dokumen.")
    parser.add_argument("--image", type=str, default="", help="Path berkas citra dokumen")
    parser.add_argument("--out", type=str, default="Hasil_Model/evaluasi_output.png", help="Path keluaran visual")
    args = parser.parse_args()

    sample_img = args.image
    if not sample_img or not os.path.isfile(sample_img):
        candidates = [
            "Proyek_P7-P9/Dataset/Halaman/train/hal_000.jpg",
            "data_uji_baru/dokumen_publaynet_001.jpg",
        ]
        for c in candidates:
            if os.path.isfile(c):
                sample_img = c
                break

    if not sample_img or not os.path.isfile(sample_img):
        print("Tidak ada berkas citra yang ditemukan untuk diuji.")
        sys.exit(1)

    print(f"[*] Menjalankan model pada citra: {sample_img}")
    model = DocumentSegmentationModel(
        block_size=35,
        c_constant=10.0,
        gaussian_kernel=5,
        min_region_area=150,
    )

    res = model.process(sample_img)
    saved_path = model.save_visual_report(res, args.out)

    print(f"[+] Selesai! Visual report disimpan di: {saved_path}")
    print("[*] Ringkasan Metrik:")
    for k, v in res.metrics.items():
        print(f"    - {k}: {v}")
    print(f"[*] Total Objek Terdeteksi: {len(res.regions)} region.")
