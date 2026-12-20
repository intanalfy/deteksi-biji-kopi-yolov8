# -*- coding: utf-8 -*-
"""
KopiVision - Deteksi jenis biji kopi (Arabika, Liberika, Robusta) dengan YOLOv8s.
Tugas Besar Pengolahan Citra.

Berkas yang dibutuhkan di folder yang sama:
  best_utama.pt   -> model utama (satu biji per foto)
  best_campur.pt  -> model eksperimental (banyak biji per foto)
Opsional: folder assets/ berisi foto anggota tim (lihat TIM_PENGEMBANG).
"""

import base64
import io
import os
from html import escape
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from ultralytics import YOLO

st.set_page_config(
    page_title="KopiVision - Deteksi Jenis Biji Kopi",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --------------------------------------------------------------------------
# DATA & KONFIGURASI (ubah di sini jika ada perubahan)
# --------------------------------------------------------------------------
MODE = {
    "Satu biji per foto (model utama)": {
        "file": "best_utama.pt",
        "imgsz": 640,
        "gaya": "info",
        "catatan": "Model utama, paling cocok untuk <b>satu biji</b> di tengah foto dengan latar polos.",
        "tampilkan_skor": True,
    },
    "Banyak biji per foto (eksperimental)": {
        "file": "best_campur.pt",
        "imgsz": 960,
        "gaya": "warn",
        "catatan": (
            "<b>Eksperimental.</b> Mendeteksi banyak biji sekaligus. "
            "Akurasi jenis sekitar <b>68%</b> pada uji internal, jadi hasilnya belum sekuat model utama."
        ),
        "tampilkan_skor": False,
    },
}

# Warna tiap jenis (dipakai di ilustrasi, kotak deteksi, dan ringkasan)
WARNA_KELAS = {
    "arabika": "#f2c078",
    "liberika": "#86b8e0",
    "robusta": "#a5d6a7",
}
WARNA_CADANGAN = "#dcae7a"

# Akurasi model utama: (nama, akurasi uji %, akurasi validasi %)
AKURASI_UTAMA = [
    ("Arabika", 100.0, 96.0),
    ("Liberika", 100.0, 95.2),
    ("Robusta", 100.0, 100.0),
]

JENIS_KOPI = [
    {
        "nama": "Arabika",
        "latin": "Coffea arabica",
        "warna": WARNA_KELAS["arabika"],
        "bentuk": "Lonjong, agak pipih",
        "ukuran": "Sedang",
        "garis": "Melengkung seperti huruf S",
    },
    {
        "nama": "Liberika",
        "latin": "Coffea liberica",
        "warna": WARNA_KELAS["liberika"],
        "bentuk": "Tidak simetris, ujung sering melengkung",
        "ukuran": "Paling besar",
        "garis": "Tidak beraturan",
    },
    {
        "nama": "Robusta",
        "latin": "Coffea canephora",
        "warna": WARNA_KELAS["robusta"],
        "bentuk": "Lebih bulat",
        "ukuran": "Relatif kecil",
        "garis": "Cenderung lurus",
    },
]

# Foto anggota: taruh di folder assets/ lalu samakan nama berkasnya.
# Jika berkas tidak ada, kartu menampilkan inisial.
TIM_PENGEMBANG = [
    {
        "nama": "Intan Alifiya",
        "peran": "Ketua kelompok",
        "npm": "23105111059",
        "status": "Mahasiswa Teknik Informatika",
        "foto": "assets/intan_alifiya.jpg",
        "inisial": "IA",
    },
    {
        "nama": "Asyifa",
        "peran": "Anggota kelompok",
        "npm": "23105111120",
        "status": "Mahasiswa Teknik Informatika",
        "foto": "assets/asyifa.jpg",
        "inisial": "AS",
    },
    {
        "nama": "Intan Fadillah",
        "peran": "Anggota kelompok",
        "npm": "23105111127",
        "status": "Mahasiswa Teknik Informatika",
        "foto": "assets/intan_fadillah.jpg",
        "inisial": "IF",
    },
]


# --------------------------------------------------------------------------
# UTILITAS
# --------------------------------------------------------------------------
def tulis(isi: str) -> None:
    """Render HTML. Indentasi dan baris kosong dibuang supaya Markdown tidak
    salah membacanya sebagai blok kode."""
    bersih = "\n".join(b.strip() for b in isi.splitlines() if b.strip())
    st.markdown(bersih, unsafe_allow_html=True)


def uri_svg(svg: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg.strip().encode("utf-8")).decode("ascii")


def persen_id(nilai: float) -> str:
    teks = f"{nilai:.1f}".replace(".", ",")
    return teks[:-2] + "%" if teks.endswith(",0") else teks + "%"


def warna_kelas(nama: str) -> str:
    return WARNA_KELAS.get(str(nama).lower(), WARNA_CADANGAN)


def hex_ke_rgb(kode: str) -> tuple:
    kode = kode.lstrip("#")
    return tuple(int(kode[i:i + 2], 16) for i in (0, 2, 4))


# --------------------------------------------------------------------------
# ILUSTRASI & IKON (SVG)
# --------------------------------------------------------------------------
def _biji(cx, cy, rot, skala, gradien, bentuk, retak, kabur=False):
    filter_biji = ' filter="url(#kabur)"' if kabur else ""
    return (
        f'<g transform="translate({cx},{cy}) rotate({rot}) scale({skala})"{filter_biji}>'
        '<ellipse cx="8" cy="16" rx="56" ry="82" fill="#000" opacity=".38" filter="url(#lembut)"/>'
        f'<path d="{bentuk}" fill="url(#{gradien})"/>'
        f'<path d="{bentuk}" fill="none" stroke="#f1d3ae" stroke-opacity=".2" stroke-width="2"/>'
        f'<path d="{retak}" fill="none" stroke="#1b0e07" stroke-width="9" stroke-linecap="round"/>'
        f'<path d="{retak}" fill="none" stroke="#d9a56e" stroke-opacity=".32" stroke-width="2" transform="translate(5,0)"/>'
        '<ellipse cx="-24" cy="-44" rx="13" ry="25" fill="#fff" opacity=".13" transform="rotate(18 -24 -44)"/>'
        "</g>"
    )


def _kotak(x, y, w, h, warna, label, lebar_label):
    s = 16
    sudut = (
        f'<path d="M{x},{y + s} V{y} H{x + s} M{x + w - s},{y} H{x + w} V{y + s} '
        f'M{x + w},{y + h - s} V{y + h} H{x + w - s} M{x + s},{y + h} H{x} V{y + h - s}" '
        f'fill="none" stroke="{warna}" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>'
    )
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{warna}" fill-opacity=".07" '
        f'stroke="{warna}" stroke-opacity=".8" stroke-width="2"/>'
        + sudut
        + f'<rect x="{x}" y="{y - 27}" width="{lebar_label}" height="25" rx="8" fill="{warna}"/>'
        + f'<text x="{x + 11}" y="{y - 9.5}" font-family="Plus Jakarta Sans, Arial, sans-serif" '
        f'font-size="13" font-weight="700" fill="#1b0e07">{label}</text>'
    )


def _kilau(x, y, skala):
    return (
        f'<path d="M0,-7 L2,-2 L7,0 L2,2 L0,7 L-2,2 L-7,0 L-2,-2Z" '
        f'transform="translate({x},{y}) scale({skala})" fill="#f1d3ae" opacity=".85"/>'
    )


def svg_ilustrasi_hero() -> str:
    gaya = (
        "<style>"
        "@keyframes pindai{0%{transform:translateY(0)}100%{transform:translateY(395px)}}"
        ".pindai{animation:pindai 5.5s ease-in-out infinite alternate}"
        "@media (prefers-reduced-motion:reduce){.pindai{animation:none}}"
        "</style>"
    )
    defs = (
        "<defs>"
        '<radialGradient id="halo" cx="50%" cy="50%" r="50%">'
        '<stop offset="0%" stop-color="#f1d3ae" stop-opacity=".5"/>'
        '<stop offset="45%" stop-color="#dcae7a" stop-opacity=".2"/>'
        '<stop offset="100%" stop-color="#dcae7a" stop-opacity="0"/></radialGradient>'
        '<radialGradient id="gA" cx="35%" cy="28%" r="85%">'
        '<stop offset="0%" stop-color="#e0aa70"/><stop offset="55%" stop-color="#a8683a"/>'
        '<stop offset="100%" stop-color="#5a3219"/></radialGradient>'
        '<radialGradient id="gL" cx="35%" cy="28%" r="85%">'
        '<stop offset="0%" stop-color="#8a5636"/><stop offset="55%" stop-color="#432517"/>'
        '<stop offset="100%" stop-color="#1c0f08"/></radialGradient>'
        '<radialGradient id="gR" cx="35%" cy="28%" r="85%">'
        '<stop offset="0%" stop-color="#b9774a"/><stop offset="55%" stop-color="#6e3f23"/>'
        '<stop offset="100%" stop-color="#2e1a0e"/></radialGradient>'
        '<linearGradient id="garis" x1="0" y1="0" x2="1" y2="0">'
        '<stop offset="0%" stop-color="#f1d3ae" stop-opacity="0"/>'
        '<stop offset="50%" stop-color="#f6dfc0" stop-opacity=".95"/>'
        '<stop offset="100%" stop-color="#f1d3ae" stop-opacity="0"/></linearGradient>'
        '<linearGradient id="jejak" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0%" stop-color="#f1d3ae" stop-opacity="0"/>'
        '<stop offset="100%" stop-color="#f1d3ae" stop-opacity=".22"/></linearGradient>'
        '<linearGradient id="sisi" x1="0" y1="0" x2="1" y2="0">'
        '<stop offset="0" stop-color="#000"/><stop offset=".2" stop-color="#fff"/>'
        '<stop offset=".8" stop-color="#fff"/><stop offset="1" stop-color="#000"/></linearGradient>'
        '<mask id="mpindai" maskUnits="userSpaceOnUse" x="90" y="-60" width="380" height="700">'
        '<rect x="90" y="-60" width="380" height="700" fill="url(#sisi)"/></mask>'
        '<filter id="lembut" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="9"/></filter>'
        '<filter id="kabur" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="2.4"/></filter>'
        "</defs>"
    )

    b_arabika = "M0,-86 C36,-84 60,-44 58,2 C56,50 30,86 -2,86 C-38,86 -60,46 -58,0 C-56,-48 -34,-86 0,-86 Z"
    b_liberika = "M-4,-92 C40,-90 72,-46 68,6 C64,60 30,94 -10,92 C-54,88 -72,44 -66,-4 C-60,-54 -34,-94 -4,-92 Z"
    b_robusta = "M0,-72 C36,-72 64,-40 64,0 C64,40 36,72 0,72 C-36,72 -64,40 -64,0 C-64,-40 -36,-72 0,-72 Z"
    r_arabika = "M0,-82 C-24,-44 24,-14 2,8 C-18,34 14,58 0,82"
    r_liberika = "M-4,-86 C18,-52 -22,-22 6,8 C28,38 -12,62 8,86"
    r_robusta = "M0,-68 C-4,-30 4,30 0,68"

    latar = (
        _biji(66, 130, 40, 0.30, "gA", b_arabika, r_arabika, True)
        + _biji(500, 104, -30, 0.26, "gL", b_liberika, r_liberika, True)
        + _biji(508, 440, 25, 0.34, "gR", b_robusta, r_robusta, True)
        + _biji(60, 448, -50, 0.28, "gL", b_liberika, r_liberika, True)
        + _biji(318, 46, 12, 0.22, "gA", b_arabika, r_arabika, True)
    )
    utama = (
        _biji(185, 215, -20, 1.0, "gA", b_arabika, r_arabika)
        + _biji(395, 246, 18, 1.08, "gL", b_liberika, r_liberika)
        + _biji(250, 425, 6, 1.0, "gR", b_robusta, r_robusta)
    )
    pindai = (
        '<g class="pindai"><g mask="url(#mpindai)">'
        '<rect x="90" y="64" width="380" height="46" fill="url(#jejak)"/>'
        '<rect x="90" y="109" width="380" height="3" rx="1.5" fill="url(#garis)"/>'
        "</g></g>"
    )
    kotak = (
        _kotak(115, 127, 140, 178, WARNA_KELAS["arabika"], "arabika", 78)
        + _kotak(315, 146, 160, 200, WARNA_KELAS["liberika"], "liberika", 84)
        + _kotak(184, 351, 132, 150, WARNA_KELAS["robusta"], "robusta", 80)
    )
    kilau = _kilau(470, 60, 1.3) + _kilau(40, 300, 1.0) + _kilau(330, 520, 1.1) + _kilau(150, 70, 0.8)

    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 560 560" width="560" height="560">'
        + gaya
        + defs
        + '<circle cx="280" cy="300" r="270" fill="url(#halo)"/>'
        + '<circle cx="280" cy="300" r="226" fill="none" stroke="#f1d3ae" stroke-opacity=".28" '
        'stroke-dasharray="2 9" stroke-linecap="round"/>'
        + '<circle cx="280" cy="300" r="262" fill="none" stroke="#f1d3ae" stroke-opacity=".12"/>'
        + latar
        + utama
        + pindai
        + kotak
        + kilau
        + "</svg>"
    )


SVG_LOGO = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40">'
    '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#f0c08a"/><stop offset="1" stop-color="#a8683a"/></linearGradient></defs>'
    '<rect x="1" y="1" width="38" height="38" rx="12" fill="#21140d" stroke="url(#g)" stroke-width="1.6"/>'
    '<g transform="translate(20,20) rotate(28)"><ellipse rx="8.5" ry="12.5" fill="url(#g)"/>'
    '<path d="M0,-11 C-3,-5 3,-2 0,1 C-3,5 3,8 0,11" fill="none" stroke="#21140d" '
    'stroke-width="1.8" stroke-linecap="round"/></g></svg>'
)

_IKON_ATAS = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#f1d3ae" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
IKON_TARGET = uri_svg(_IKON_ATAS + '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3"/></svg>')
IKON_GRID = uri_svg(_IKON_ATAS + '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/></svg>')
IKON_KAMERA = uri_svg(_IKON_ATAS + '<path d="M4 8h3l2-3h6l2 3h3a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1z"/><circle cx="12" cy="13" r="3.5"/></svg>')
IKON_PANAH = uri_svg('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#1c110a" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14M13 6l6 6-6 6"/></svg>')


# --------------------------------------------------------------------------
# GAYA (CSS)
# --------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
:root{
  --bg:#17100c; --panel:rgba(255,244,230,.045); --line:rgba(226,190,150,.2);
  --gold:#dcae7a; --gold2:#f1d3ae; --cream:#fbefdf; --muted:#c9b29b; --ink:#1c110a;
  --serif:'Fraunces',Georgia,'Times New Roman',serif;
  --sans:'Plus Jakarta Sans',system-ui,-apple-system,'Segoe UI',sans-serif;
}
html{scroll-behavior:smooth;}
html,body,[class*="css"],.stApp{font-family:var(--sans);}
.stApp{
  background:
    radial-gradient(880px 520px at 86% -4%,rgba(220,174,122,.22),transparent 62%),
    linear-gradient(180deg,#1b120d 0%,#150e0a 60%,#110b08 100%);
  color:var(--cream);
}
[data-testid="stMain"]{scroll-behavior:smooth;}
header[data-testid="stHeader"]{background:transparent;}
[data-testid="stToolbar"],[data-testid="stDecoration"],#MainMenu,footer,
[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"]{display:none !important;}
.block-container,[data-testid="stMainBlockContainer"]{max-width:1320px;padding:4.8rem 2.2rem 3rem;}
a:focus-visible,button:focus-visible{outline:2px solid var(--gold);outline-offset:3px;}

/* ---------- Navigasi ---------- */
.nav{position:fixed;top:0;left:0;right:0;z-index:1000002;display:flex;align-items:center;justify-content:space-between;
  gap:16px;padding:12px clamp(14px,4vw,44px);background:rgba(23,16,12,.78);
  backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);border-bottom:1px solid var(--line);}
.brand{display:flex;align-items:center;gap:10px;text-decoration:none !important;color:var(--cream) !important;
  font-family:var(--serif) !important;font-weight:600;font-size:1.3rem;letter-spacing:-.01em;}
.brand img{width:34px;height:34px;display:block;}
.nav-links{display:flex;gap:4px;}
.nav-links a{color:var(--muted) !important;text-decoration:none !important;font-weight:600;font-size:.9rem;
  padding:8px 14px;border-radius:999px;transition:background .2s,color .2s;}
.nav-links a:hover{color:var(--cream) !important;background:rgba(220,174,122,.14);}
.nav-cta{background:linear-gradient(135deg,#f0c08a,#dcae7a 50%,#b9783f);color:var(--ink) !important;
  text-decoration:none !important;font-weight:700;font-size:.88rem;padding:9px 18px;border-radius:12px;
  white-space:nowrap;transition:transform .2s,box-shadow .2s;}
.nav-cta:hover{transform:translateY(-1px);box-shadow:0 8px 22px rgba(220,174,122,.35);}
@media(max-width:900px){.nav-links{display:none;}}
.anchor{display:block;position:relative;top:-92px;visibility:hidden;height:0;}

/* ---------- Hero ---------- */
.hero{display:grid;grid-template-columns:1.05fr 1.1fr .82fr;gap:28px;align-items:center;padding:12px 0 6px;}
.pill{display:inline-flex;align-items:center;gap:8px;background:rgba(220,174,122,.13);
  border:1px solid rgba(220,174,122,.4);color:var(--gold2);padding:7px 15px;border-radius:999px;
  font-size:.82rem;font-weight:600;}
.pill i{width:7px;height:7px;border-radius:50%;background:var(--gold);display:inline-block;box-shadow:0 0 10px var(--gold);}
.hero h1{font-family:var(--serif) !important;font-weight:600;font-size:clamp(2.5rem,4.7vw,4.1rem);line-height:1.05;
  letter-spacing:-.025em;margin:20px 0 16px;padding:0;
  background:linear-gradient(180deg,#fff4e3 0%,#f1d3ae 58%,#dcae7a 100%);
  -webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;}
.hero .lead{color:var(--muted);font-size:1.05rem;line-height:1.7;max-width:470px;margin:0 0 26px;}
.cta-row{display:flex;flex-wrap:wrap;gap:12px;margin-bottom:26px;}
.btn{display:inline-flex;align-items:center;gap:10px;padding:13px 22px;border-radius:13px;font-weight:700;
  font-size:.95rem;text-decoration:none !important;transition:transform .2s,box-shadow .2s,background .2s;}
.btn img{width:18px;height:18px;display:block;}
.btn-primary{background:linear-gradient(135deg,#f3c995 0%,#dcae7a 48%,#a8683a 100%);color:var(--ink) !important;
  box-shadow:0 10px 28px rgba(220,174,122,.32),inset 0 1px 0 rgba(255,255,255,.4);}
.btn-primary:hover{transform:translateY(-2px);box-shadow:0 16px 36px rgba(220,174,122,.48);}
.btn-ghost{background:rgba(255,255,255,.05);border:1px solid var(--line);color:var(--cream) !important;}
.btn-ghost:hover{background:rgba(220,174,122,.14);transform:translateY(-2px);}
.legend{display:flex;flex-wrap:wrap;gap:10px;}
.legend span{display:inline-flex;align-items:center;gap:8px;font-size:.86rem;font-weight:600;color:var(--cream);
  padding:6px 12px;border-radius:999px;background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.1);}
.legend b{width:10px;height:10px;border-radius:50%;display:inline-block;}
.hero-art{display:flex;justify-content:center;}
.hero-art img{width:100%;max-width:480px;height:auto;display:block;filter:drop-shadow(0 30px 44px rgba(0,0,0,.5));}
.hero-cards{display:flex;flex-direction:column;gap:14px;}
.glass{background:linear-gradient(135deg,rgba(255,244,230,.09),rgba(255,244,230,.03));
  border:1px solid rgba(241,211,174,.22);border-radius:18px;
  backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);box-shadow:0 14px 34px rgba(0,0,0,.32);}
.fcard{display:flex;align-items:center;gap:14px;padding:16px 18px;text-decoration:none !important;
  transition:transform .2s,border-color .2s;}
.fcard:hover{transform:translateX(-3px);border-color:rgba(241,211,174,.5);}
.fcard .ico{flex:0 0 44px;height:44px;border-radius:13px;background:rgba(220,174,122,.16);
  border:1px solid rgba(220,174,122,.4);display:flex;align-items:center;justify-content:center;}
.fcard .ico img{width:22px;height:22px;display:block;}
.fcard h4{margin:0;padding:0;color:var(--cream) !important;font-size:.98rem;font-weight:700;line-height:1.3;}
.fcard p{margin:3px 0 0;color:var(--muted);font-size:.82rem;line-height:1.45;}
.fcard .arr{margin-left:auto;color:var(--gold);font-size:1.4rem;line-height:1;}
@media(max-width:1180px){
  .hero{grid-template-columns:1fr 1fr;}
  .hero-cards{grid-column:1/-1;flex-direction:row;flex-wrap:wrap;}
  .hero-cards .fcard{flex:1 1 250px;}
}
@media(max-width:760px){.hero{grid-template-columns:1fr;}.hero-art img{max-width:380px;}}

/* ---------- Judul bagian ---------- */
.sec-head{display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:8px 28px;
  margin:68px 0 24px;padding-bottom:14px;border-bottom:1px solid var(--line);}
.sec-head h2{font-family:var(--serif) !important;font-weight:600;font-size:clamp(1.7rem,2.7vw,2.3rem);letter-spacing:-.015em;
  margin:0;padding:0;color:var(--cream);}
.sec-head p{margin:0;color:var(--muted);max-width:430px;line-height:1.55;font-size:.95rem;}

/* ---------- Panel deteksi ---------- */
.st-key-panel_deteksi{background:linear-gradient(160deg,rgba(255,244,230,.065),rgba(255,244,230,.02));
  border:1px solid rgba(241,211,174,.22) !important;border-radius:24px !important;padding:26px 28px !important;
  box-shadow:0 24px 60px rgba(0,0,0,.42);}
.st-key-panel_deteksi [data-testid="stWidgetLabel"] p{color:var(--gold2);font-weight:700;font-size:.9rem;}
.st-key-panel_deteksi [data-testid="stRadio"] label p{color:var(--cream);}
.st-key-panel_deteksi [data-testid="stFileUploader"] section{background:rgba(255,244,230,.035);
  border:1.5px dashed rgba(220,174,122,.5);border-radius:18px;}
.st-key-panel_deteksi [data-testid="stFileUploader"] section:hover{border-color:var(--gold);background:rgba(220,174,122,.07);}
.st-key-panel_deteksi hr{border-color:var(--line);margin:1.1rem 0;}
[data-testid="stExpander"]{border:1px solid var(--line) !important;border-radius:14px !important;background:rgba(255,255,255,.03);}
[data-testid="stImage"] img{border-radius:18px;border:1px solid rgba(241,211,174,.22);box-shadow:0 16px 40px rgba(0,0,0,.4);}
.stDownloadButton button{background:linear-gradient(135deg,#f3c995,#dcae7a 50%,#a8683a) !important;color:var(--ink) !important;
  border:none !important;border-radius:12px !important;font-weight:700 !important;padding:.6rem 1rem !important;
  transition:transform .2s,box-shadow .2s;}
.stDownloadButton button:hover{transform:translateY(-1px);box-shadow:0 10px 24px rgba(220,174,122,.4);}
.stDownloadButton button p{color:var(--ink) !important;}
.note{border-radius:14px;padding:12px 16px;font-size:.9rem;line-height:1.6;border:1px solid;margin:6px 0 4px;}
.note.info{background:rgba(220,174,122,.1);border-color:rgba(220,174,122,.34);color:var(--gold2);}
.note.warn{background:rgba(134,184,224,.1);border-color:rgba(134,184,224,.42);color:#cfe4f5;}
.stat-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-bottom:14px;}
.stat-card{padding:15px 16px;border-radius:15px;background:rgba(220,174,122,.1);border:1px solid rgba(220,174,122,.3);}
.stat-label{font-size:.8rem;color:var(--muted);font-weight:600;}
.stat-value{font-family:var(--serif);font-size:1.8rem;font-weight:600;color:var(--cream);line-height:1.2;margin-top:3px;}
.kelas-row{padding:12px 14px;border-radius:14px;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08);margin-bottom:10px;}
.kelas-head{display:flex;align-items:center;gap:10px;}
.dot{width:12px;height:12px;border-radius:50%;display:inline-block;}
.kelas-nama{font-weight:700;color:var(--cream);}
.kelas-jumlah{margin-left:auto;font-weight:700;color:var(--gold2);}
.bar{height:8px;border-radius:99px;background:rgba(255,255,255,.09);margin:9px 0 6px;overflow:hidden;}
.bar span{display:block;height:100%;border-radius:99px;}
.kelas-sub{font-size:.8rem;color:var(--muted);}
.empty{display:flex;align-items:center;gap:18px;padding:26px 24px;border-radius:20px;
  border:1.5px dashed rgba(220,174,122,.32);background:rgba(255,255,255,.025);color:var(--muted);}
.empty img{width:52px;height:52px;flex:0 0 52px;}
.empty b{display:block;color:var(--cream);font-size:1.05rem;margin-bottom:3px;}
.empty span{line-height:1.55;font-size:.93rem;}

/* ---------- Cara kerja ---------- */
.steps{display:grid;grid-template-columns:repeat(3,1fr);position:relative;}
.steps::before{content:"";position:absolute;left:18px;right:18px;top:18px;height:1px;
  background:linear-gradient(90deg,var(--gold),rgba(220,174,122,.12));}
.step{padding-right:28px;position:relative;}
.step .num{width:36px;height:36px;border-radius:50%;border:1.5px solid var(--gold);color:var(--gold2);
  display:flex;align-items:center;justify-content:center;font-weight:700;background:var(--bg);position:relative;z-index:1;}
.step h4{margin:16px 0 6px;padding:0;font-size:1.08rem;color:var(--cream);font-weight:700;}
.step p{margin:0;color:var(--muted);font-size:.93rem;line-height:1.65;max-width:310px;}
@media(max-width:860px){.steps{grid-template-columns:1fr;gap:26px;}.steps::before{display:none;}}

/* ---------- Tabel jenis kopi ---------- */
.tabel-wrap{overflow-x:auto;border:1px solid var(--line);border-radius:20px;background:var(--panel);}
.tabel-ciri{width:100%;border-collapse:collapse;min-width:620px;border:0 !important;}
.tabel-ciri thead,.tabel-ciri tbody,.tabel-ciri tr{border:0 !important;background:transparent !important;}
.tabel-ciri th,.tabel-ciri td{padding:16px 20px;text-align:left;vertical-align:top;border:0;
  border-bottom:1px solid var(--line);background:transparent;}
.tabel-ciri tr:last-child td{border-bottom:0;}
.tabel-ciri th{font-family:var(--serif);font-weight:600;font-size:1.2rem;color:var(--cream);}
.tabel-ciri th small{display:block;font-family:var(--sans);font-style:italic;font-weight:500;color:var(--muted);
  font-size:.8rem;margin-top:3px;}
.tabel-ciri td{color:var(--muted);font-size:.94rem;line-height:1.55;}
.tabel-ciri td.baris{color:var(--gold2);font-weight:600;white-space:nowrap;width:1%;}
.tabel-ciri .warna{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:9px;}
.catatan-kecil{color:var(--muted);font-size:.85rem;margin:12px 4px 0;line-height:1.55;}

/* ---------- Model ---------- */
.model-grid{display:grid;grid-template-columns:1.35fr 1fr;gap:18px;align-items:start;}
@media(max-width:900px){.model-grid{grid-template-columns:1fr;}}
.panel{padding:26px 26px;border-radius:22px;background:linear-gradient(160deg,rgba(255,244,230,.07),rgba(255,244,230,.02));
  border:1px solid rgba(241,211,174,.22);}
.panel.tenang{background:rgba(255,244,230,.03);border:1px dashed rgba(134,184,224,.4);}
.panel h3{font-family:var(--serif) !important;font-weight:600;font-size:1.4rem;margin:0 0 4px;padding:0;color:var(--cream);}
.panel .sub{color:var(--muted);font-size:.9rem;margin:0 0 18px;line-height:1.55;}
.acc-row{display:grid;grid-template-columns:86px 1fr auto;align-items:center;gap:12px;margin-bottom:12px;}
.acc-row .n{font-weight:700;color:var(--cream);font-size:.93rem;}
.acc-row .bar{margin:0;}
.acc-row em{font-style:normal;color:var(--muted);font-size:.82rem;white-space:nowrap;}
.panel .penutup{margin:16px 0 0;color:var(--gold2);font-size:.92rem;line-height:1.6;}
.panel p.isi{margin:0 0 12px;color:var(--muted);line-height:1.65;font-size:.94rem;}
.panel .angka{font-family:var(--serif);font-size:2.3rem;font-weight:600;color:var(--cream);line-height:1.1;}

/* ---------- Tim ---------- */
.tim-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;}
@media(max-width:860px){.tim-grid{grid-template-columns:1fr;}}
.tim-card{padding:26px 18px;text-align:center;}
.avatar{width:104px;height:104px;border-radius:50%;object-fit:cover;border:3px solid var(--gold);display:block;margin:0 auto 14px;}
.avatar.fb{display:flex;align-items:center;justify-content:center;background:linear-gradient(135deg,#dcae7a,#6f4e37);
  color:var(--ink);font-family:var(--serif);font-size:2rem;font-weight:700;}
.badge{display:inline-block;background:rgba(220,174,122,.16);color:var(--gold2);border:1px solid rgba(220,174,122,.4);
  padding:3px 12px;border-radius:999px;font-size:.8rem;font-weight:600;margin-bottom:8px;}
.tim-nama{font-family:var(--serif);font-size:1.25rem;font-weight:600;color:var(--cream);}
.tim-npm{font-size:.92rem;font-weight:600;color:var(--gold);margin-top:3px;}
.tim-status{font-size:.85rem;color:var(--muted);margin-top:4px;}

/* ---------- Footer ---------- */
.app-footer{text-align:center;color:#a38f7b;font-size:.85rem;margin-top:56px;padding-top:16px;border-top:1px solid var(--line);}

@media (prefers-reduced-motion:reduce){
  html,[data-testid="stMain"]{scroll-behavior:auto;}
  *{transition:none !important;}
}
</style>
"""


# --------------------------------------------------------------------------
# BAGIAN-BAGIAN HALAMAN
# --------------------------------------------------------------------------
def judul_bagian(judul: str, deskripsi: str = "") -> None:
    p = f"<p>{deskripsi}</p>" if deskripsi else ""
    tulis(f'<div class="sec-head"><h2>{judul}</h2>{p}</div>')


def bagian_nav() -> None:
    tulis(
        f"""
        <div class="nav">
          <a class="brand" href="#beranda"><img src="{uri_svg(SVG_LOGO)}" alt=""><span>Kopi<span style="color:var(--gold)">Vision</span></span></a>
          <div class="nav-links">
            <a href="#beranda">Beranda</a>
            <a href="#deteksi">Deteksi</a>
            <a href="#cara-kerja">Cara kerja</a>
            <a href="#jenis-kopi">Jenis kopi</a>
            <a href="#model">Model</a>
            <a href="#tim">Tim</a>
          </div>
          <a class="nav-cta" href="#deteksi">Mulai deteksi</a>
        </div>
        """
    )


def bagian_hero() -> None:
    legenda = "".join(
        f'<span><b style="background:{warna}"></b>{nama}</span>'
        for nama, warna in (
            ("Arabika", WARNA_KELAS["arabika"]),
            ("Liberika", WARNA_KELAS["liberika"]),
            ("Robusta", WARNA_KELAS["robusta"]),
        )
    )
    fitur = [
        (IKON_TARGET, "Satu biji per foto", "Model utama dengan akurasi validasi 96,8%."),
        (IKON_GRID, "Banyak biji sekaligus", "Mode eksperimental, akurasi jenis sekitar 68%."),
        (IKON_KAMERA, "Kamera atau galeri", "Potret langsung dari HP atau unggah foto."),
    ]
    kartu = "".join(
        f'<a class="fcard glass" href="#deteksi"><span class="ico"><img src="{ikon}" alt=""></span>'
        f"<span><h4>{judul}</h4><p>{isi}</p></span><span class=\"arr\">&rsaquo;</span></a>"
        for ikon, judul, isi in fitur
    )
    tulis('<span id="beranda" class="anchor"></span>')
    tulis(
        f"""
        <section class="hero">
          <div>
            <span class="pill"><i></i>Tugas Besar Pengolahan Citra</span>
            <h1>Kenali jenis kopi dari satu foto</h1>
            <p class="lead">Unggah atau potret biji kopi sangrai. Aplikasi ini mengenali Arabika, Liberika, dan Robusta dengan model YOLOv8s.</p>
            <div class="cta-row">
              <a class="btn btn-primary" href="#deteksi">Mulai deteksi<img src="{IKON_PANAH}" alt=""></a>
              <a class="btn btn-ghost" href="#model">Lihat akurasi model</a>
            </div>
            <div class="legend">{legenda}</div>
          </div>
          <div class="hero-art"><img src="{uri_svg(svg_ilustrasi_hero())}" alt="Ilustrasi tiga biji kopi dengan kotak deteksi"></div>
          <div class="hero-cards">{kartu}</div>
        </section>
        """
    )


# ---- Deteksi ----
@st.cache_resource(show_spinner=False)
def muat_model(jalur: str) -> YOLO:
    if not os.path.exists(jalur):
        raise FileNotFoundError(
            f"File model '{jalur}' tidak ditemukan. Pastikan berkas ada di folder yang sama dengan app.py."
        )
    return YOLO(jalur)


def baca_gambar(berkas) -> Image.Image:
    gambar = ImageOps.exif_transpose(Image.open(berkas))
    return gambar.convert("RGB")


def muat_font(ukuran: int):
    for nama in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf"):
        try:
            return ImageFont.truetype(nama, ukuran)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=ukuran)
    except TypeError:
        return ImageFont.load_default()


def gambar_hasil(gambar: Image.Image, hasil, nama_kelas: dict, tampilkan_skor: bool) -> Image.Image:
    """Menggambar kotak deteksi dengan warna tiap jenis."""
    keluaran = gambar.copy()
    boxes = hasil.boxes
    if boxes is None or len(boxes) == 0:
        return keluaran

    pena = ImageDraw.Draw(keluaran)
    sisi = max(keluaran.size)
    tebal = max(2, round(sisi / 320))
    font = muat_font(max(12, round(sisi / (48 if tampilkan_skor else 64))))
    pad = max(2, tebal * 2)

    xyxy = boxes.xyxy.cpu().numpy()
    kelas = boxes.cls.cpu().numpy().astype(int)
    skor = boxes.conf.cpu().numpy()

    for (x1, y1, x2, y2), k, s in zip(xyxy, kelas, skor):
        nama = str(nama_kelas.get(int(k), k))
        warna = hex_ke_rgb(warna_kelas(nama))
        pena.rounded_rectangle([x1, y1, x2, y2], radius=tebal * 3, outline=warna, width=tebal)
        label = f"{nama.capitalize()} {s * 100:.0f}%" if tampilkan_skor else nama.capitalize()
        kiri, atas, kanan, bawah = pena.textbbox((0, 0), label, font=font)
        lebar, tinggi = kanan - kiri, bawah - atas
        ly = y1 - tinggi - pad * 2
        if ly < 0:
            ly = y1
        pena.rounded_rectangle([x1, ly, x1 + lebar + pad * 2, ly + tinggi + pad * 2], radius=tebal * 2, fill=warna)
        pena.text((x1 + pad - kiri, ly + pad - atas), label, font=font, fill=(28, 17, 10))
    return keluaran


def hitung_ringkasan(hasil, nama_kelas: dict):
    boxes = hasil.boxes
    if boxes is None or len(boxes) == 0:
        return 0, pd.DataFrame(columns=["Jenis", "Jumlah", "Rata-rata keyakinan (%)"]), 0.0
    kelas = boxes.cls.cpu().numpy().astype(int)
    skor = boxes.conf.cpu().numpy()
    data = pd.DataFrame(
        {
            "Jenis": [str(nama_kelas.get(int(k), f"Kelas {k}")).capitalize() for k in kelas],
            "Keyakinan": skor * 100.0,
        }
    )
    ringkas = (
        data.groupby("Jenis", as_index=False)
        .agg(Jumlah=("Jenis", "count"), Rata=("Keyakinan", "mean"))
        .sort_values("Jumlah", ascending=False)
        .reset_index(drop=True)
    )
    ringkas["Rata"] = ringkas["Rata"].round(1)
    ringkas.columns = ["Jenis", "Jumlah", "Rata-rata keyakinan (%)"]
    return len(data), ringkas, float(data["Keyakinan"].mean())


def ke_png(gambar: Image.Image) -> bytes:
    buf = io.BytesIO()
    gambar.save(buf, format="PNG")
    return buf.getvalue()


def html_hasil(total: int, ringkas: pd.DataFrame, rata_rata: float) -> str:
    terbanyak = ringkas.iloc[0]["Jenis"]
    kartu = (
        '<div class="stat-grid">'
        f'<div class="stat-card"><div class="stat-label">Total biji</div><div class="stat-value">{total}</div></div>'
        f'<div class="stat-card"><div class="stat-label">Jenis terbanyak</div><div class="stat-value">{escape(str(terbanyak))}</div></div>'
        f'<div class="stat-card"><div class="stat-label">Keyakinan rata-rata</div><div class="stat-value">{rata_rata:.0f}%</div></div>'
        "</div>"
    )
    baris = ""
    for _, r in ringkas.iterrows():
        warna = warna_kelas(r["Jenis"])
        lebar = r["Jumlah"] / total * 100
        baris += (
            '<div class="kelas-row"><div class="kelas-head">'
            f'<span class="dot" style="background:{warna}"></span>'
            f'<span class="kelas-nama">{escape(str(r["Jenis"]))}</span>'
            f'<span class="kelas-jumlah">{int(r["Jumlah"])} biji</span></div>'
            f'<div class="bar"><span style="width:{lebar:.1f}%;background:{warna}"></span></div>'
            f'<div class="kelas-sub">Rata-rata keyakinan {r["Rata-rata keyakinan (%)"]:.1f}%</div></div>'
        )
    return kartu + baris


def bagian_deteksi() -> None:
    tulis('<span id="deteksi" class="anchor"></span>')
    judul_bagian("Mulai deteksi", "Pilih mode, atur ambang keyakinan, lalu unggah foto atau gunakan kamera.")

    with st.container(border=True, key="panel_deteksi"):
        kiri, kanan = st.columns([3, 2], gap="large")
        with kiri:
            nama_mode = st.radio("Mode deteksi", list(MODE.keys()))
            info = MODE[nama_mode]
            tulis(f'<div class="note {info["gaya"]}">{info["catatan"]}</div>')
        with kanan:
            ambang = st.slider(
                "Ambang keyakinan",
                0.10,
                0.90,
                0.40,
                0.05,
                help="Turunkan jika biji tidak terdeteksi. Naikkan agar deteksi lebih ketat.",
            )
            st.caption(f"Model aktif: `{info['file']}` dengan ukuran gambar {info['imgsz']} px.")

        st.divider()
        sumber = st.radio("Sumber gambar", ["Unggah gambar", "Kamera"], horizontal=True)
        if sumber == "Kamera":
            berkas = st.camera_input("Ambil foto biji kopi", label_visibility="collapsed")
        else:
            berkas = st.file_uploader(
                "Unggah foto biji kopi (JPG, JPEG, atau PNG)",
                type=["jpg", "jpeg", "png"],
                label_visibility="collapsed",
            )

        with st.expander("Tips foto agar hasil lebih baik"):
            st.markdown(
                "- Gunakan alas polos, misalnya kertas putih tanpa tulisan.\n"
                "- Beri cahaya merata dari atas dan hindari bayangan tajam.\n"
                "- Model utama: letakkan satu biji di tengah dan penuhi sebagian besar bingkai.\n"
                "- Banyak biji: beri jarak antarbiji supaya tidak bertumpuk."
            )

        if berkas is None:
            tulis(
                f"""
                <div class="empty"><img src="{uri_svg(SVG_LOGO)}" alt="">
                <div><b>Belum ada foto</b><span>Unggah foto atau ambil gambar dengan kamera. Hasil deteksi akan muncul di sini.</span></div></div>
                """
            )
            return

        try:
            model = muat_model(info["file"])
        except Exception as galat:  # noqa: BLE001
            st.error(f"Model tidak dapat dimuat. {galat}")
            return

        gambar = baca_gambar(berkas)
        larik_bgr = np.ascontiguousarray(np.array(gambar)[:, :, ::-1])  # YOLO membaca numpy sebagai BGR

        with st.spinner("Mendeteksi biji kopi..."):
            hasil = model.predict(
                source=larik_bgr,
                conf=ambang,
                imgsz=info["imgsz"],
                device="cpu",
                verbose=False,
            )[0]
            tampil = gambar_hasil(gambar, hasil, model.names, info["tampilkan_skor"])
            total, ringkas, rata_rata = hitung_ringkasan(hasil, model.names)

        st.divider()
        kolom_gambar, kolom_info = st.columns([3, 2], gap="large")
        with kolom_gambar:
            st.image(tampil, caption=f"Hasil deteksi: {nama_mode}", use_container_width=True)
            st.download_button(
                "Unduh gambar hasil (PNG)",
                data=ke_png(tampil),
                file_name="hasil_deteksi_kopi.png",
                mime="image/png",
                use_container_width=True,
            )
        with kolom_info:
            if total == 0:
                st.warning(
                    "Tidak ada biji terdeteksi. Turunkan ambang keyakinan atau gunakan foto berlatar polos."
                )
            else:
                tulis(html_hasil(total, ringkas, rata_rata))
                if rata_rata < 60:
                    st.info(
                        "Keyakinan rata-rata di bawah 60%. Coba foto ulang dengan latar polos dan cahaya merata."
                    )
                with st.expander("Lihat tabel rinci"):
                    st.dataframe(ringkas, hide_index=True, use_container_width=True)


def bagian_cara_kerja() -> None:
    tulis('<span id="cara-kerja" class="anchor"></span>')
    judul_bagian("Cara kerja", "Tiga langkah dari foto sampai hasil.")
    langkah = [
        ("Pilih mode", "Model utama untuk satu biji, atau mode eksperimental untuk banyak biji."),
        ("Unggah atau potret", "Gunakan foto berlatar polos dengan cahaya merata."),
        ("Baca hasilnya", "Lihat kotak berwarna, jumlah tiap jenis, dan keyakinan model. Hasil dapat diunduh sebagai PNG."),
    ]
    isi = "".join(
        f'<div class="step"><div class="num">{i}</div><h4>{judul}</h4><p>{teks}</p></div>'
        for i, (judul, teks) in enumerate(langkah, start=1)
    )
    tulis(f'<div class="steps">{isi}</div>')


def bagian_jenis_kopi() -> None:
    tulis('<span id="jenis-kopi" class="anchor"></span>')
    judul_bagian("Jenis kopi", "Perbandingan ciri umum ketiga jenis yang dikenali model.")
    kepala = "".join(
        f'<th><span class="warna" style="background:{j["warna"]}"></span>{j["nama"]}<small>{j["latin"]}</small></th>'
        for j in JENIS_KOPI
    )

    def baris(label: str, kunci: str) -> str:
        sel = "".join(f"<td>{j[kunci]}</td>" for j in JENIS_KOPI)
        return f'<tr><td class="baris">{label}</td>{sel}</tr>'

    tulis(
        f"""
        <div class="tabel-wrap"><table class="tabel-ciri">
        <thead><tr><th></th>{kepala}</tr></thead>
        <tbody>{baris("Bentuk", "bentuk")}{baris("Ukuran", "ukuran")}{baris("Garis tengah", "garis")}</tbody>
        </table></div>
        <p class="catatan-kecil">Ini ciri umum. Biji sangrai dapat bervariasi menurut asal dan tingkat sangrai.</p>
        """
    )


def bagian_model() -> None:
    tulis('<span id="model" class="anchor"></span>')
    judul_bagian("Model dan akurasinya", "Hasil pengujian pada data yang tidak dipakai untuk melatih.")
    baris = "".join(
        f'<div class="acc-row"><span class="n">{nama}</span>'
        f'<div class="bar"><span style="width:{valid}%;background:{warna_kelas(nama)}"></span></div>'
        f"<em>uji {persen_id(uji)}, validasi {persen_id(valid)}</em></div>"
        for nama, uji, valid in AKURASI_UTAMA
    )
    tulis(
        f"""
        <div class="model-grid">
          <div class="panel">
            <h3>Model utama</h3>
            <p class="sub">Satu biji per foto. YOLOv8s dengan ukuran gambar 640 px.</p>
            {baris}
            <p class="penutup">mAP50 bernilai 1,0 pada data uji maupun validasi. Akurasi validasi keseluruhan 96,8%.</p>
          </div>
          <div class="panel tenang">
            <h3>Model eksperimental</h3>
            <p class="sub">Banyak biji per foto. YOLOv8s dengan ukuran gambar 960 px.</p>
            <div class="angka">sekitar 68%</div>
            <p class="isi">akurasi jenis pada uji internal, dengan mAP50 sekitar 0,74.</p>
            <p class="isi">Jenis liberika masih sering salah dikenali. Model ini masih dalam pengembangan.</p>
          </div>
        </div>
        <div class="note info" style="margin-top:16px">
          <b>Keterbatasan.</b> Model dilatih dengan foto pada latar dan pencahayaan tertentu.
          Pada latar, cahaya, atau kamera yang berbeda, hasilnya dapat menurun. Gunakan alas polos dan cahaya merata.
        </div>
        """
    )


def foto_ke_base64(jalur: str) -> Optional[str]:
    if not jalur or not os.path.exists(jalur):
        return None
    try:
        img = ImageOps.exif_transpose(Image.open(jalur)).convert("RGB")
        img.thumbnail((320, 320))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:  # noqa: BLE001
        return None


def kartu_tim(a: dict) -> str:
    b64 = foto_ke_base64(a.get("foto", ""))
    if b64:
        avatar = f'<img class="avatar" src="data:image/jpeg;base64,{b64}" alt="{escape(a["nama"])}">'
    else:
        avatar = f'<div class="avatar fb">{escape(a.get("inisial", ""))}</div>'
    return (
        '<div class="tim-card glass">'
        f"{avatar}"
        f'<span class="badge">{escape(a["peran"])}</span>'
        f'<div class="tim-nama">{escape(a["nama"])}</div>'
        f'<div class="tim-npm">NPM {escape(a["npm"])}</div>'
        f'<div class="tim-status">{escape(a["status"])}</div>'
        "</div>"
    )


def bagian_tim() -> None:
    tulis('<span id="tim" class="anchor"></span>')
    judul_bagian("Tim pengembang", "Tugas Besar Pengolahan Citra: deteksi jenis biji kopi dengan YOLOv8.")
    kartu = "".join(kartu_tim(a) for a in TIM_PENGEMBANG)
    tulis(f'<div class="tim-grid">{kartu}</div>')


def main() -> None:
    tulis(CSS)
    bagian_nav()
    bagian_hero()
    bagian_deteksi()
    bagian_cara_kerja()
    bagian_jenis_kopi()
    bagian_model()
    bagian_tim()
    nama_tim = ", ".join(a["nama"] for a in TIM_PENGEMBANG)
    tulis(f'<div class="app-footer">KopiVision, dikembangkan oleh {escape(nama_tim)}. Dibangun dengan YOLOv8 dan Streamlit.</div>')


main()