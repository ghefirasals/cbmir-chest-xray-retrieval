"""
RontgenMirip: cari foto rontgen dada yang paling mirip (Streamlit).

Jalankan:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import core

# ---------------------------------------------------------------- identitas (ubah sesuai kebutuhan)
APP_NAME = "RontgenMirip"
PROJECT_TITLE = (
    "Implementasi Content-Based Medical Image Retrieval pada Citra X-Ray Dada Menggunakan "
    "Pretrained Vision Model dan Cosine Similarity"
)
COURSE = "Final Project Image Retrieval, Informatika, Universitas Muhammadiyah Malang"
TEAM = "Akbar Hernandi Condro Wibowo, Ghefira Salsabila, Muh.Rafi Rahmadya Januwardhana" 
PAGES = [("home", "Beranda"), ("search", "Cari rontgen"), ("history", "Riwayat"), ("guide", "Panduan"), ("about", "Tentang")]

# ---------------------------------------------------------------- ikon
_ICON = {
    "zap": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/>',
    "download": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/>',
    "lock": '<rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>',
    "list": '<line x1="8" y1="6" x2="21" y2="6"/><line x1="8" y1="12" x2="21" y2="12"/><line x1="8" y1="18" x2="21" y2="18"/><circle cx="4" cy="6" r="1"/><circle cx="4" cy="12" r="1"/><circle cx="4" cy="18" r="1"/>',
    "search": '<circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>',
    "columns": '<rect x="3" y="3" width="7" height="18" rx="1"/><rect x="14" y="3" width="7" height="18" rx="1"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    "user": '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
    "book": '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/>',
    "eye": '<path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/>',
    "cap": '<path d="M22 10L12 5 2 10l10 5 10-5z"/><path d="M6 12v5c3 2 9 2 12 0v-5"/>',
}


def icon(name: str, size: int = 22) -> str:
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
            f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{_ICON[name]}</svg>')


def tile(name: str, tone: str) -> str:
    return f'<div class="ico {tone}">{icon(name)}</div>'


LUNG = ('<svg viewBox="0 0 220 200" aria-hidden="true"><g fill="currentColor" opacity=".92"><path d="M96 52 C 60 56, 30 100, 28 150 C 27 175, '
        '45 186, 66 180 C 86 174, 96 160, 98 138 C 100 110, 98 80, 96 52 Z"/><path d="M124 52 C 160 56, 190 100, 192 150 C 193 175, 175 186, '
        '154 180 C 134 174, 124 160, 122 138 C 120 110, 122 80, 124 52 Z"/></g><g fill="none" stroke="#fff" stroke-width="7" '
        'stroke-linecap="round" opacity=".9"><path d="M110 8 V68"/><path d="M110 68 L78 100 L66 128"/><path d="M110 68 L142 100 L154 128"/></g></svg>')

# ---------------------------------------------------------------- gaya
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root{
  --bg:#F3F6FD; --card:#fff; --ink:#14204A; --muted:#5A6788; --line:#E4EAF7;
  --blue:#2F6BFF; --blue-d:#1E4FD8; --blue-l:#EAF0FF; --violet:#7C5CFF; --teal:#14B8A6;
  --green:#12A150; --green-l:#E3F6EC; --orange:#E8710A; --orange-l:#FFF0DF;
  --sh:0 1px 2px rgba(20,40,90,.05),0 16px 36px -14px rgba(47,80,200,.22);
  --sh-lg:0 2px 4px rgba(20,40,90,.06),0 28px 56px -18px rgba(47,80,200,.32);
}
.stApp{
  background:
    radial-gradient(900px 520px at 6% -6%,rgba(120,160,255,.38),transparent 60%),
    radial-gradient(800px 520px at 100% 2%,rgba(170,140,255,.30),transparent 60%),
    radial-gradient(900px 620px at 50% 110%,rgba(110,225,205,.26),transparent 60%),
    var(--bg);
  background-attachment:fixed;color:var(--ink);font-family:'Plus Jakarta Sans',system-ui,sans-serif;
}
.stApp p,.stApp li,.stApp label,.stApp input,.stApp button,.stApp h1,.stApp h2,.stApp h3,.stApp h4{font-family:'Plus Jakarta Sans',system-ui,sans-serif;}
[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="stToolbar"],#MainMenu,footer,header[data-testid="stHeader"]{display:none!important;}
.block-container{max-width:1080px;padding:1.2rem 1.4rem 4rem;}
[data-testid="stVerticalBlock"]{gap:1.15rem;}
[data-testid="stMarkdownContainer"] p{margin:0;}

/* ---------- navigasi ---------- */
.stApp .st-key-nav{position:sticky;top:.7rem;z-index:60;background:rgba(255,255,255,.78);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);
  border:1px solid rgba(255,255,255,.9);border-radius:20px;padding:.55rem .75rem;box-shadow:var(--sh);margin-bottom:1rem;}
.stApp .st-key-nav [data-testid="stVerticalBlock"]{gap:0;}
.stApp .st-key-nav [data-testid="stHorizontalBlock"]{gap:.3rem;flex-wrap:wrap;align-items:center;}
.stApp .st-key-nav [data-testid="stColumn"]{width:auto!important;flex:0 0 auto!important;min-width:0!important;}
.stApp .st-key-nav [data-testid="stColumn"]:first-child{flex:1 1 auto!important;}
.brand{display:flex;align-items:center;gap:.65rem;}
.brand .lg{width:40px;height:40px;border-radius:13px;background:linear-gradient(135deg,#5B8CFF,#2F6BFF 55%,#7C5CFF);display:grid;place-items:center;color:#fff;
  box-shadow:0 8px 18px -6px rgba(47,107,255,.6);}
.brand .lg svg{width:23px;height:23px;}
.brand b{font-size:1.18rem;font-weight:800;letter-spacing:-.02em;}
.brand small{display:block;color:var(--muted);font-size:.72rem;font-weight:500;margin-top:-.1rem;}
.stApp .st-key-nav button{border-radius:12px;font-weight:600;padding:.5rem 1rem;min-height:0;white-space:nowrap;font-size:.92rem;}
.stApp .st-key-nav button[kind="secondary"],.stApp .st-key-nav button[data-testid="stBaseButton-secondary"]{background:transparent;border:0;box-shadow:none;color:var(--muted);}
.stApp .st-key-nav button[kind="secondary"]:hover,.stApp .st-key-nav button[data-testid="stBaseButton-secondary"]:hover{background:var(--blue-l);color:var(--blue);}
.stApp .st-key-nav button[kind="primary"],.stApp .st-key-nav button[data-testid="stBaseButton-primary"]{background:var(--blue-l);color:var(--blue-d);border:0;box-shadow:none;}

/* ---------- tombol ---------- */
.stApp button[kind="primary"],.stApp button[data-testid="stBaseButton-primary"]{background:linear-gradient(135deg,#4A82FF,#2F6BFF 60%,#5B5BFF);color:#fff;border:0;border-radius:14px;
  font-weight:700;padding:.75rem 1.5rem;box-shadow:0 12px 24px -8px rgba(47,107,255,.6);transition:transform .15s,box-shadow .15s;}
.stApp button[kind="primary"]:hover,.stApp button[data-testid="stBaseButton-primary"]:hover{transform:translateY(-2px);box-shadow:0 16px 28px -8px rgba(47,107,255,.7);color:#fff;}
.stApp button[kind="secondary"],.stApp button[data-testid="stBaseButton-secondary"],.stApp [data-testid="stDownloadButton"] button{background:var(--card);color:var(--ink);
  border:1px solid var(--line);border-radius:14px;font-weight:600;padding:.75rem 1.5rem;box-shadow:0 2px 6px rgba(20,40,90,.05);}
.stApp button[kind="secondary"]:hover,.stApp button[data-testid="stBaseButton-secondary"]:hover,.stApp [data-testid="stDownloadButton"] button:hover{border-color:var(--blue);color:var(--blue);}
.stApp button:focus-visible{outline:3px solid rgba(47,107,255,.4);outline-offset:2px;}

/* ---------- hero ---------- */
.stApp .st-key-hero{position:relative;overflow:hidden;border-radius:34px;padding:3.2rem 3.2rem 3rem;color:#fff;
  background:linear-gradient(135deg,#1B45D6 0%,#2F6BFF 48%,#7C5CFF 100%);box-shadow:var(--sh-lg);}
.st-key-hero::before{content:"";position:absolute;width:520px;height:520px;right:-140px;top:-200px;border-radius:50%;background:radial-gradient(circle,rgba(255,255,255,.28),transparent 65%);}
.st-key-hero::after{content:"";position:absolute;width:420px;height:420px;left:-120px;bottom:-220px;border-radius:50%;background:radial-gradient(circle,rgba(20,184,166,.35),transparent 65%);}
.st-key-hero [data-testid="stHorizontalBlock"]{position:relative;z-index:2;}
.hpill{display:inline-flex;align-items:center;gap:.5rem;background:rgba(255,255,255,.18);border:1px solid rgba(255,255,255,.35);border-radius:99px;padding:.4rem .95rem;font-weight:600;font-size:.86rem;margin-bottom:1.1rem;}
.hpill i{width:8px;height:8px;border-radius:50%;background:#7CF2D8;box-shadow:0 0 0 4px rgba(124,242,216,.3);}
.hero h1{font-size:clamp(2.1rem,4.4vw,3.2rem);line-height:1.08;font-weight:800;letter-spacing:-.03em;margin:0 0 1.1rem;color:#fff;}
.hero h1 em{font-style:normal;background:linear-gradient(90deg,#BFE3FF,#7CF2D8);-webkit-background-clip:text;background-clip:text;color:transparent;}
.hero p{font-size:1.1rem;line-height:1.7;color:rgba(255,255,255,.86);max-width:30rem;}
.st-key-hero button[kind="primary"],.st-key-hero button[data-testid="stBaseButton-primary"]{background:#fff;color:var(--blue-d);box-shadow:0 14px 28px -10px rgba(0,0,0,.45);}
.st-key-hero button[kind="primary"]:hover,.st-key-hero button[data-testid="stBaseButton-primary"]:hover{color:var(--blue-d);box-shadow:0 18px 32px -10px rgba(0,0,0,.5);}
.st-key-hero button[kind="secondary"],.st-key-hero button[data-testid="stBaseButton-secondary"]{background:rgba(255,255,255,.16);color:#fff;border:1px solid rgba(255,255,255,.4);box-shadow:none;}
.st-key-hero button[kind="secondary"]:hover,.st-key-hero button[data-testid="stBaseButton-secondary"]:hover{background:rgba(255,255,255,.26);color:#fff;border-color:#fff;}
.mock{position:relative;height:330px;max-width:420px;margin:0 auto;}
.mock .q,.mock .r{position:absolute;background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.42);border-radius:20px;backdrop-filter:blur(8px);
  box-shadow:0 18px 36px -14px rgba(10,20,80,.5);}
.mock .q{left:0;top:96px;width:128px;padding:.9rem;text-align:center;font-weight:700;font-size:.82rem;}
.mock .q .lt{width:70px;height:70px;margin:0 auto .5rem;border-radius:16px;background:rgba(255,255,255,.2);display:grid;place-items:center;color:#fff;}
.mock .q .lt svg{width:44px;}
.mock .r{right:0;width:216px;padding:.7rem .85rem;display:flex;gap:.7rem;align-items:center;}
.mock .r .lt{flex:none;width:48px;height:48px;border-radius:13px;background:rgba(255,255,255,.22);display:grid;place-items:center;color:#fff;}
.mock .r .lt svg{width:30px;}
.mock .r b{font-size:.82rem;display:block;margin-bottom:.35rem;}
.mock .r .bb{height:6px;border-radius:9px;background:rgba(255,255,255,.28);overflow:hidden;}
.mock .r .bb i{display:block;height:100%;border-radius:9px;background:linear-gradient(90deg,#BFE3FF,#7CF2D8);}
.mock .r1{top:8px;} .mock .r2{top:122px;transform:translateX(-14px);} .mock .r3{top:236px;}
.mock svg.cv{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;}
@media (max-width:820px){.mock{display:none;}.stApp .st-key-hero{padding:2rem 1.5rem;border-radius:26px;}}

/* ---------- bagian & kartu ---------- */
.sec{margin:2.8rem 0 .2rem;}
.sec h2{font-size:1.8rem;font-weight:800;letter-spacing:-.025em;margin:0 0 .45rem;}
.sec p.sub{color:var(--muted);font-size:1.03rem;line-height:1.65;max-width:40rem;}
.sec .kick{display:inline-block;font-weight:700;font-size:.82rem;color:var(--blue);background:var(--blue-l);border-radius:99px;padding:.25rem .8rem;margin-bottom:.7rem;}
.row3{display:grid;grid-template-columns:repeat(3,1fr);gap:1.2rem;margin-top:1.2rem;}
.row4{display:grid;grid-template-columns:repeat(4,1fr);gap:1.1rem;margin-top:1.2rem;}
@media (max-width:900px){.row4{grid-template-columns:repeat(2,1fr);}}
@media (max-width:640px){.row3,.row4{grid-template-columns:1fr;}}
.card{position:relative;background:var(--card);border:1px solid rgba(255,255,255,.9);border-radius:24px;padding:1.6rem;box-shadow:var(--sh);}
.card h3{font-size:1.08rem;font-weight:700;margin:.15rem 0 .45rem;letter-spacing:-.01em;}
.card p{color:var(--muted);line-height:1.65;font-size:.95rem;}
.card.lift{transition:transform .2s,box-shadow .2s;} .card.lift:hover{transform:translateY(-4px);box-shadow:var(--sh-lg);}
.ico{width:48px;height:48px;border-radius:15px;display:grid;place-items:center;color:#fff;margin-bottom:1rem;box-shadow:0 10px 20px -8px rgba(40,70,200,.5);}
.ico.b{background:linear-gradient(135deg,#5B8CFF,#2F6BFF);} .ico.v{background:linear-gradient(135deg,#9B82FF,#6D4BFF);}
.ico.t{background:linear-gradient(135deg,#34D1BF,#0EA894);} .ico.o{background:linear-gradient(135deg,#FFAE5C,#F07A12);}
.stepcard .num{position:absolute;right:1.3rem;top:.9rem;font-size:3.4rem;font-weight:800;line-height:1;color:var(--blue);opacity:.09;}
.note{display:flex;gap:.8rem;align-items:flex-start;background:linear-gradient(135deg,#FFF6E9,#FFEFD9);border:1px solid #FFD9AE;border-radius:20px;
  padding:1.1rem 1.3rem;color:#7A3E00;line-height:1.65;font-size:.95rem;box-shadow:0 8px 20px -12px rgba(232,113,10,.4);}
.note svg{flex:none;margin-top:.12rem;color:var(--orange);} .note b{color:#5E2F00;}
.stApp .st-key-cta{position:relative;overflow:hidden;border-radius:30px;padding:2.4rem 2.6rem;color:#fff;margin-top:1.4rem;
  background:linear-gradient(120deg,#16348F,#2F6BFF 60%,#6B5BFF);box-shadow:var(--sh-lg);}
.st-key-cta::before{content:"";position:absolute;width:380px;height:380px;right:-90px;top:-150px;border-radius:50%;background:radial-gradient(circle,rgba(255,255,255,.25),transparent 65%);}
.st-key-cta [data-testid="stVerticalBlock"]{position:relative;z-index:2;}
.cta h2{color:#fff;font-size:1.7rem;font-weight:800;letter-spacing:-.02em;margin:0 0 .35rem;} .cta p{color:rgba(255,255,255,.85);font-size:1.02rem;}
.st-key-cta button[kind="primary"],.st-key-cta button[data-testid="stBaseButton-primary"]{background:#fff;color:var(--blue-d);box-shadow:0 14px 28px -10px rgba(0,0,0,.45);}
.st-key-cta button[kind="primary"]:hover,.st-key-cta button[data-testid="stBaseButton-primary"]:hover{color:var(--blue-d);}

/* ---------- halaman ---------- */
.ph{margin:1.2rem 0 .2rem;}
.ph h1{font-size:2.3rem;font-weight:800;letter-spacing:-.03em;margin:0 0 .4rem;}
.ph p{color:var(--muted);font-size:1.05rem;line-height:1.6;}
.stepper{display:flex;align-items:center;gap:.7rem;flex-wrap:wrap;margin:.4rem 0 .2rem;}
.stepper .s{display:flex;align-items:center;gap:.6rem;background:rgba(255,255,255,.7);border:1px solid var(--line);border-radius:99px;padding:.4rem 1rem .4rem .45rem;
  font-weight:600;font-size:.9rem;color:var(--muted);}
.stepper .s i{font-style:normal;width:28px;height:28px;border-radius:50%;background:#E8EEFB;color:var(--muted);display:grid;place-items:center;font-size:.82rem;font-weight:800;}
.stepper .s.on{background:#fff;color:var(--ink);border-color:#BCD0FF;box-shadow:0 8px 18px -10px rgba(47,107,255,.6);}
.stepper .s.on i{background:linear-gradient(135deg,#5B8CFF,#2F6BFF);color:#fff;}
.stepper .s.ok i{background:var(--green);color:#fff;} .stepper .s.ok{color:var(--ink);}
.stepper .ln{width:28px;height:2px;background:var(--line);border-radius:2px;}
@media (max-width:640px){.stepper .ln{display:none;}}
.stApp .st-key-upl{background:var(--card);border:1px solid rgba(255,255,255,.9);border-radius:26px;padding:1.7rem 1.7rem 1.4rem;box-shadow:var(--sh);}
.stApp .st-key-upl [data-testid="stVerticalBlock"]{gap:1.4rem;}
.stApp .st-key-cmp{background:var(--card);border:1px solid rgba(255,255,255,.9);border-radius:26px;padding:1.6rem;box-shadow:var(--sh);}
[data-testid="stFileUploader"] section{background:linear-gradient(160deg,#F2F6FF,#F8F5FF);border:2px dashed #A9C0FA;border-radius:20px;padding:1.8rem;}
[data-testid="stFileUploader"] section:hover{border-color:var(--blue);}
[data-testid="stFileUploader"] small{color:var(--muted);}
[data-testid="stFileUploader"] label p,[data-testid="stSelectSlider"] label p,[data-testid="stSelectbox"] label p{font-weight:700;font-size:.95rem;}
[data-baseweb="select"]>div{border-radius:12px;}
[data-testid="stSelectSlider"]{padding:.2rem .4rem .6rem;}
[data-testid="stButtonGroup"] button{border-radius:12px!important;font-weight:600;}
.tips{position:relative;overflow:hidden;background:linear-gradient(160deg,#fff,#F4F7FF);border:1px solid rgba(255,255,255,.9);border-radius:26px;padding:1.7rem;box-shadow:var(--sh);height:100%;}
.tips b{font-size:1.05rem;display:block;margin-bottom:.8rem;}
.tips ul{list-style:none;margin:0;padding:0;display:grid;gap:.8rem;}
.tips li{display:flex;gap:.7rem;align-items:flex-start;color:var(--muted);line-height:1.55;font-size:.95rem;}
.tips li::before{content:"✓";flex:none;width:22px;height:22px;border-radius:50%;background:var(--green-l);color:var(--green);display:grid;place-items:center;font-size:.78rem;font-weight:800;margin-top:.05rem;}
.warmup{display:flex;gap:.8rem;align-items:flex-start;background:linear-gradient(135deg,#EAF0FF,#F1ECFF);border:1px solid #CFDDFF;border-radius:18px;padding:1rem 1.2rem;color:#244A9E;font-size:.94rem;line-height:1.55;}
.empty{background:rgba(255,255,255,.6);border:2px dashed #CBD7F1;border-radius:24px;padding:2.4rem 1.5rem;text-align:center;color:var(--muted);}
.empty b{display:block;color:var(--ink);font-size:1.08rem;margin:.6rem 0 .2rem;}
.empty .eic{width:58px;height:58px;border-radius:18px;margin:0 auto;background:var(--blue-l);color:var(--blue);display:grid;place-items:center;}

/* ---------- hasil ---------- */
.sumcard{display:grid;grid-template-columns:200px 1fr;gap:1.8rem;align-items:center;background:var(--card);border:1px solid rgba(255,255,255,.9);
  border-radius:28px;padding:1.6rem;box-shadow:var(--sh-lg);}
@media (max-width:700px){.sumcard{grid-template-columns:1fr;}}
.qimg{border-radius:18px;overflow:hidden;background:#000;box-shadow:0 14px 28px -12px rgba(10,20,60,.6);}
.qimg img{display:block;width:100%;}
.qcap{font-size:.82rem;color:var(--muted);text-align:center;margin-top:.55rem;font-weight:600;}
.sumtxt{font-size:1.22rem;font-weight:700;line-height:1.45;letter-spacing:-.01em;margin:0 0 1.1rem;}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:.8rem;margin-bottom:1.1rem;}
.tile{border-radius:18px;padding:.85rem 1rem;border:1px solid var(--line);background:#F8FAFF;}
.tile b{display:block;font-size:1.9rem;font-weight:800;line-height:1.1;letter-spacing:-.03em;}
.tile span{font-size:.82rem;color:var(--muted);font-weight:600;}
.tile.n{background:var(--green-l);border-color:#C5EBD5;} .tile.n b{color:var(--green);}
.tile.p{background:var(--orange-l);border-color:#FFD9AE;} .tile.p b{color:var(--orange);}
.bar{display:flex;height:12px;border-radius:99px;overflow:hidden;background:#EAEFF8;}
.bar i{display:block;height:100%;} .bar .n{background:linear-gradient(90deg,#34C77B,#12A150);} .bar .p{background:linear-gradient(90deg,#FFAE5C,#E8710A);}
.rtitle{font-size:1.4rem;font-weight:800;letter-spacing:-.02em;margin:.6rem 0 0;}
.rsub{color:var(--muted);font-size:.95rem;}
.rgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(188px,1fr));gap:1.2rem;}
.rc{background:var(--card);border:1px solid rgba(255,255,255,.9);border-radius:22px;overflow:hidden;box-shadow:var(--sh);transition:transform .2s,box-shadow .2s;}
.rc:hover{transform:translateY(-4px);box-shadow:var(--sh-lg);}
.rc .im{position:relative;background:#0b0f16;}
.rc .im img{display:block;width:100%;aspect-ratio:1/1;object-fit:cover;}
.rc .rk{position:absolute;left:12px;top:12px;background:#fff;color:var(--ink);font-weight:800;font-size:.82rem;border-radius:99px;padding:.2rem .65rem;box-shadow:0 4px 10px rgba(0,0,0,.25);}
.rc .bd{padding:1rem 1.05rem 1.15rem;}
.chip{display:inline-block;font-weight:700;font-size:.8rem;border-radius:99px;padding:.22rem .75rem;}
.chip.n{background:var(--green-l);color:var(--green);} .chip.p{background:var(--orange-l);color:var(--orange);}
.rc .mt{display:flex;justify-content:space-between;font-size:.82rem;color:var(--muted);margin:.85rem 0 .4rem;font-weight:500;}
.rc .mt b{color:var(--ink);}
.rc .sb{height:7px;border-radius:9px;background:#EAEFF8;overflow:hidden;}
.rc .sb i{display:block;height:100%;border-radius:9px;background:linear-gradient(90deg,#5B8CFF,#7C5CFF);}
.cmp{display:grid;grid-template-columns:1fr 1fr;gap:1.4rem;margin-top:.4rem;}
@media (max-width:640px){.cmp{grid-template-columns:1fr;}}
.cmp .qimg img{aspect-ratio:1/1;object-fit:cover;}
.cmp .cap{text-align:center;margin-top:.7rem;font-weight:700;font-size:.92rem;}
.cmp .cap small{display:block;color:var(--muted);font-weight:500;margin-top:.15rem;}
.hgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:1.2rem;}
.hc{display:flex;gap:1rem;align-items:center;background:var(--card);border-radius:22px;padding:1rem;box-shadow:var(--sh);border:1px solid rgba(255,255,255,.9);}
.hc img{width:84px;height:84px;border-radius:14px;object-fit:cover;flex:none;background:#000;}
.hc b{display:block;font-size:.95rem;margin-bottom:.3rem;} .hc span{color:var(--muted);font-size:.85rem;display:block;line-height:1.5;}

/* ---------- panduan ---------- */
[data-testid="stExpander"]{background:var(--card);border:1px solid rgba(255,255,255,.9)!important;border-radius:20px!important;box-shadow:var(--sh);}
[data-testid="stExpander"] summary{font-weight:600;padding:.7rem .5rem;}
.glos{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:1rem;margin-top:1.1rem;}
.foot{margin-top:3.4rem;padding-top:1.4rem;border-top:1px solid var(--line);color:var(--muted);font-size:.85rem;line-height:1.7;text-align:center;}
</style>
"""


def html(s: str) -> None:
    st.markdown("\n".join(l.strip() for l in s.strip().splitlines() if l.strip()), unsafe_allow_html=True)


def goto(page: str) -> None:
    st.session_state["page"] = page


def fmt_pct(s: float) -> int:
    return int(round(max(0.0, min(1.0, float(s))) * 100))


def header() -> None:
    with st.container(key="nav"):
        cols = st.columns([1] + [1] * len(PAGES), vertical_alignment="center")
        with cols[0]:
            html(f'<div class="brand"><div class="lg">{LUNG}</div><div><b>{APP_NAME}</b><small>Cari rontgen dada yang mirip</small></div></div>')
        for col, (key, label) in zip(cols[1:], PAGES):
            col.button(label, key=f"nav_{key}", type="primary" if st.session_state["page"] == key else "secondary",
                       on_click=goto, args=(key,))


def note(text: str) -> None:
    html(f'<div class="note">{icon("shield", 22)}<div>{text}</div></div>')


# ---------------------------------------------------------------- beranda
def page_home() -> None:
    with st.container(key="hero"):
        left, right = st.columns([1.15, 1], gap="large", vertical_alignment="center")
        with left:
            html(f"""
            <div class="hero"><span class="hpill"><i></i>Cari dengan gambar, bukan kata</span>
            <h1>Temukan rontgen dada yang <em>paling mirip</em> dalam hitungan detik</h1>
            <p>Unggah satu foto rontgen dada. {APP_NAME} mencarikan foto-foto rontgen lain yang tampilannya paling serupa,
            lengkap dengan urutan dan labelnya.</p></div>
            """)
            b1, b2 = st.columns(2)
            b1.button("Mulai cari rontgen", type="primary", key="h_go", on_click=goto, args=("search",))
            b2.button("Baca panduan", key="h_guide", on_click=goto, args=("guide",))
        with right:
            html(f"""
            <div class="mock">
              <svg class="cv" viewBox="0 0 420 330" fill="none" stroke="rgba(255,255,255,.55)" stroke-width="2" stroke-dasharray="5 7" stroke-linecap="round">
                <path d="M128 160 C 160 160, 170 50, 200 50"/><path d="M128 160 C 160 160, 170 164, 200 164"/><path d="M128 160 C 160 160, 170 278, 200 278"/></svg>
              <div class="q"><div class="lt">{LUNG}</div>Fotomu</div>
              <div class="r r1"><div class="lt">{LUNG}</div><div style="flex:1"><b>Peringkat 1</b><div class="bb"><i style="width:94%"></i></div></div></div>
              <div class="r r2"><div class="lt">{LUNG}</div><div style="flex:1"><b>Peringkat 2</b><div class="bb"><i style="width:88%"></i></div></div></div>
              <div class="r r3"><div class="lt">{LUNG}</div><div style="flex:1"><b>Peringkat 3</b><div class="bb"><i style="width:81%"></i></div></div></div>
            </div>
            """)

    html(f"""
    <div class="sec"><span class="kick">Cara pakai</span><h2>Cukup tiga langkah</h2><p class="sub">Tidak perlu daftar akun dan tidak perlu mengetik apa pun.</p></div>
    <div class="row3">
      <div class="card stepcard lift"><span class="num">1</span>{tile("upload", "b")}<h3>Unggah foto rontgen</h3>
        <p>Pilih foto rontgen dada dari komputer atau ponselmu. Format JPG atau PNG.</p></div>
      <div class="card stepcard lift"><span class="num">2</span>{tile("search", "v")}<h3>Sistem mencari</h3>
        <p>Fotomu dibandingkan dengan ribuan foto rontgen lain secara otomatis.</p></div>
      <div class="card stepcard lift"><span class="num">3</span>{tile("eye", "t")}<h3>Lihat dan bandingkan</h3>
        <p>Foto yang paling mirip tampil berurutan. Kamu bisa menyandingkannya langsung dengan fotomu.</p></div>
    </div>

    <div class="sec"><span class="kick">Keunggulan</span><h2>Dibuat supaya mudah dipakai</h2></div>
    <div class="row4" style="margin-top:.6rem">
      <div class="card lift">{tile("zap", "b")}<h3>Cepat</h3><p>Hasil muncul otomatis begitu foto selesai diunggah.</p></div>
      <div class="card lift">{tile("columns", "v")}<h3>Bisa disandingkan</h3><p>Bandingkan fotomu dengan hasil pilihan secara berdampingan.</p></div>
      <div class="card lift">{tile("lock", "t")}<h3>Tanpa akun</h3><p>Tidak perlu mendaftar. Foto tidak disimpan ke disk atau basis data.</p></div>
      <div class="card lift">{tile("download", "o")}<h3>Bisa diunduh</h3><p>Simpan daftar hasil sebagai tabel CSV untuk catatan belajarmu.</p></div>
    </div>

    <div class="sec"><span class="kick">Untuk siapa</span><h2>Cocok untuk belajar dan penelitian</h2></div>
    <div class="row3" style="margin-top:.6rem">
      <div class="card">{tile("book", "b")}<h3>Pelajar dan mahasiswa</h3><p>Lihat variasi tampilan rontgen dada lewat contoh yang mirip, tanpa mencarinya satu per satu.</p></div>
      <div class="card">{tile("cap", "v")}<h3>Peneliti</h3><p>Pakai hasil pencarian sebagai bahan telaah, dan unduh daftarnya untuk dianalisis.</p></div>
      <div class="card">{tile("user", "t")}<h3>Masyarakat umum</h3><p>Penasaran seperti apa rontgen yang mirip dengan milikmu? Cukup unggah dan lihat.</p></div>
    </div>
    <div style="height:1.4rem"></div>
    """)
    note("<b>Penting:</b> aplikasi ini hanya mencari gambar yang tampak serupa. Ia tidak mendiagnosis penyakit dan tidak menggantikan "
         "pemeriksaan dokter. Jika kamu merasa tidak sehat, periksakan diri ke tenaga kesehatan.")
    with st.container(key="cta"):
        html('<div class="cta"><h2>Siap mencoba?</h2><p>Siapkan satu foto rontgen dada, lalu mulai pencarian.</p></div>')
        st.button("Mulai cari rontgen", type="primary", key="h_go2", on_click=goto, args=("search",))


# ---------------------------------------------------------------- cari
@st.cache_data(show_spinner=False, ttl=900, max_entries=8)
def _query_vector(digest: str, data: bytes):
    index = core.load_index()
    gray, info = core.decode_upload(data)
    return core.embed_query(gray, index), gray, info


def stepper(active: int) -> None:
    labels = ["Unggah foto", "Pencarian otomatis", "Lihat hasil"]
    parts = []
    for i, lab in enumerate(labels, 1):
        cls = "ok" if i < active else ("on" if i == active else "")
        mark = "✓" if i < active else str(i)
        parts.append(f'<div class="s {cls}"><i>{mark}</i>{lab}</div>')
    html('<div class="stepper">' + '<div class="ln"></div>'.join(parts) + "</div>")


def results_html(index, ranks, ids, sims) -> str:
    cards = []
    for rank, i, s in zip(ranks, ids, sims):
        i = int(i)
        lab = index.class_names[int(index.y[i])]
        cls = "n" if lab.upper() == "NORMAL" else "p"
        img = core.get_db_image(index, i) or core.placeholder_image()
        pct = fmt_pct(s)
        cards.append(
            f'<div class="rc"><div class="im"><img alt="Rontgen mirip peringkat {rank}" src="data:image/jpeg;base64,{core.to_b64(img)}"/>'
            f'<span class="rk">#{rank}</span></div><div class="bd"><span class="chip {cls}">{lab.title()}</span>'
            f'<div class="mt"><span>Kemiripan</span><b>{pct}%</b></div><div class="sb"><i style="width:{pct}%"></i></div></div></div>'
        )
    return '<div class="rgrid">' + "".join(cards) + "</div>"


def render_results(index, gray, digest: str, ids, sims) -> None:
    counts = np.bincount(index.y[ids], minlength=len(index.class_names))
    names = [c.title() for c in index.class_names]
    kk = len(ids)
    pn, pp = 100 * counts[0] / kk, 100 * counts[1] / kk
    qb64 = core.to_b64(Image.fromarray(gray))

    hist = st.session_state.setdefault("history", [])
    entry = dict(d=digest, t=datetime.now().strftime("%H:%M"), img=core.to_b64(Image.fromarray(gray).resize((120, 120))),
                 k=kk, n=int(counts[0]), p=int(counts[1]), nn=names[0], pn=names[1])
    if hist and hist[0]["d"] == digest:
        hist[0] = entry
    else:
        hist.insert(0, entry)
        del hist[20:]

    html(f"""
    <div class="sumcard">
      <div><div class="qimg"><img alt="Foto yang kamu unggah" src="data:image/jpeg;base64,{qb64}"/></div><div class="qcap">Fotomu</div></div>
      <div><p class="sumtxt">Ini {kk} foto yang paling mirip dengan fotomu.</p>
        <div class="tiles"><div class="tile"><b>{kk}</b><span>foto ditemukan</span></div>
          <div class="tile n"><b>{counts[0]}</b><span>berlabel {names[0]}</span></div>
          <div class="tile p"><b>{counts[1]}</b><span>berlabel {names[1]}</span></div></div>
        <div class="bar"><i class="n" style="width:{pn:.1f}%"></i><i class="p" style="width:{pp:.1f}%"></i></div></div>
    </div>
    """)
    note("<b>Ingat:</b> label di sini milik foto-foto pembanding, bukan penilaian untuk fotomu. Hasil ini hanya menunjukkan "
         "kemiripan tampilan dan bukan diagnosis.")

    html('<div class="rtitle">Foto yang paling mirip</div><p class="rsub">Diurutkan dari yang paling mirip. Gunakan filter untuk menyaring berdasarkan label.</p>')
    choice = st.segmented_control("Tampilkan", ["Semua", names[0], names[1]], default="Semua", key="flt", label_visibility="collapsed") or "Semua"
    ranks = np.arange(1, kk + 1)
    if choice == "Semua":
        sel = np.ones(kk, dtype=bool)
    else:
        sel = np.array([index.class_names[int(index.y[i])].title() == choice for i in ids])
    if sel.any():
        html(results_html(index, ranks[sel], ids[sel], sims[sel]))
    else:
        html(f'<div class="empty"><b>Tidak ada foto berlabel {choice}</b>Coba pilih "Semua" atau tambah jumlah foto yang ditampilkan.</div>')

    with st.container(key="cmp"):
        html(f'<div class="rtitle" style="margin:0">Bandingkan berdampingan</div><p class="rsub">Pilih satu hasil untuk disandingkan dengan fotomu.</p>')
        pick = st.selectbox("Pilih hasil", list(range(1, kk + 1)), format_func=lambda r: f"Peringkat #{r}: {index.class_names[int(index.y[ids[r - 1]])].title()}",
                            label_visibility="collapsed", key="cmp_pick")
        i = int(ids[pick - 1])
        other = core.get_db_image(index, i) or core.placeholder_image()
        lab = index.class_names[int(index.y[i])].title()
        html(f"""
        <div class="cmp">
          <div><div class="qimg"><img alt="Fotomu" src="data:image/jpeg;base64,{qb64}"/></div><div class="cap">Fotomu</div></div>
          <div><div class="qimg"><img alt="Hasil peringkat {pick}" src="data:image/jpeg;base64,{core.to_b64(other)}"/></div>
            <div class="cap">Peringkat #{pick}: {lab}<small>Kemiripan {fmt_pct(sims[pick - 1])}%</small></div></div>
        </div>
        """)

    df = pd.DataFrame({
        "peringkat": range(1, kk + 1),
        "label": [index.class_names[int(index.y[i])].title() for i in ids],
        "kemiripan_persen": [fmt_pct(s) for s in sims],
        "berkas": [core.basename(index.paths[int(i)]) for i in ids],
    })
    st.download_button("Unduh hasil (CSV)", df.to_csv(index=False).encode("utf-8"), "hasil_pencarian.csv", "text/csv")


def page_search(index) -> None:
    html('<div class="ph"><h1>Cari rontgen yang mirip</h1><p>Unggah satu foto rontgen dada. Hasilnya langsung muncul di bawah.</p></div>')
    if index is None:
        note("<b>Fitur pencarian belum aktif.</b> Berkas basis data belum dipasang di aplikasi ini. (Untuk pengembang: lihat README.md.)")
        return

    uploaded_stage = st.session_state.get("_has_upload", False)
    stepper(3 if uploaded_stage else 1)

    left, right = st.columns([1.5, 1], gap="large")
    with left:
        with st.container(key="upl"):
            up = st.file_uploader("Unggah foto rontgen dada", type=["jpg", "jpeg", "png"],
                                  help="Format JPG, JPEG, atau PNG. Berkas DICOM belum didukung.")
            k = st.select_slider("Berapa foto yang ingin ditampilkan?", options=[5, 10, 15, 20], value=10)
    with right:
        html("""<div class="tips"><b>Agar hasilnya bagus</b><ul>
        <li>Pakai rontgen dada tampak depan</li>
        <li>Gunakan berkas asli, bukan foto layar atau cetakan</li>
        <li>Pastikan tidak ada nama atau identitas pasien</li>
        <li>Foto yang tajam dan tidak terpotong memberi hasil lebih baik</li></ul></div>""")

    st.session_state["_has_upload"] = up is not None
    state = core.warm_state(index)
    if state == "loading":
        html('<div class="warmup"><span>⏳</span><span><b>Mesin pencari sedang disiapkan.</b> Pertama kali bisa beberapa menit '
             '(model diunduh sekali saja). Kamu boleh langsung unggah foto, hasilnya muncul begitu siap.</span></div>')
    if up is None:
        html(f'<div class="empty"><div class="eic">{icon("upload", 28)}</div><b>Belum ada foto</b>Unggah foto di atas, pencarian berjalan otomatis.</div>')
        return

    data = up.getvalue()
    digest = hashlib.sha1(data).hexdigest()
    try:
        with st.spinner("Menyiapkan mesin pencari, pertama kali bisa beberapa menit…" if state == "loading" else "Sedang mencari foto yang mirip…"):
            q, gray, info = _query_vector(digest, data)
            ids, sims = core.search(q, index, k)
    except ValueError as e:
        st.error(str(e))
        return
    except ImportError as e:
        st.error(f"Ada komponen yang belum terpasang ({e}). Jalankan: pip install -r requirements.txt")
        return
    except Exception as e:
        st.error(f"Pencarian belum berhasil: {e}")
        return

    if info["colorful"]:
        st.warning("Foto ini tampak berwarna, mungkin foto layar atau hasil cetak. Hasilnya bisa kurang tepat. Gunakan berkas rontgen aslinya bila ada.")
    if info["tiny"]:
        st.warning("Ukuran foto cukup kecil, jadi hasilnya bisa kurang tepat.")
    render_results(index, gray, digest, ids, sims)


# ---------------------------------------------------------------- riwayat
def page_history() -> None:
    html('<div class="ph"><h1>Riwayat pencarian</h1><p>Pencarian yang kamu lakukan pada sesi ini. Riwayat hanya ada di memori dan hilang saat halaman ditutup.</p></div>')
    hist = st.session_state.get("history", [])
    if not hist:
        html(f'<div class="empty"><div class="eic">{icon("search", 28)}</div><b>Belum ada riwayat</b>Pencarian yang kamu lakukan akan muncul di sini.</div>')
        st.button("Mulai cari rontgen", type="primary", key="hist_go", on_click=goto, args=("search",))
        return
    cards = "".join(
        f'<div class="hc"><img alt="Foto pencarian" src="data:image/jpeg;base64,{h["img"]}"/><div><b>Pukul {h["t"]}</b>'
        f'<span>{h["k"]} foto mirip</span><span>{h["n"]} {h["nn"]}, {h["p"]} {h["pn"]}</span></div></div>'
        for h in hist
    )
    html(f'<div class="hgrid">{cards}</div>')
    c1, _ = st.columns([1, 3])
    c1.button("Hapus riwayat", key="hist_clear", on_click=lambda: st.session_state.update(history=[]))


# ---------------------------------------------------------------- panduan
def page_guide() -> None:
    html('<div class="ph"><h1>Panduan</h1><p>Jawaban singkat untuk pertanyaan yang sering muncul.</p></div>')
    note("<b>Bukan alat diagnosis.</b> Aplikasi ini untuk belajar dan penelitian. Keputusan medis harus selalu berdasarkan pemeriksaan tenaga kesehatan.")
    html(f"""
    <div class="glos">
      <div class="card">{tile("upload", "b")}<h3>1. Unggah</h3><p>Buka menu Cari rontgen, lalu pilih foto rontgen dada.</p></div>
      <div class="card">{tile("list", "v")}<h3>2. Baca hasil</h3><p>Foto diurutkan dari yang paling mirip. Gunakan filter label bila perlu.</p></div>
      <div class="card">{tile("columns", "t")}<h3>3. Bandingkan</h3><p>Sandingkan fotomu dengan salah satu hasil untuk melihat perbedaannya.</p></div>
    </div>
    <div class="sec" style="margin-top:2.2rem"><h2>Pertanyaan umum</h2></div>
    """)
    faqs = [
        ("Foto seperti apa yang bisa diunggah?",
         "Foto rontgen dada tampak depan dalam format JPG, JPEG, atau PNG. Berkas DICOM belum didukung."),
        ("Apakah hasilnya berarti saya sakit atau sehat?",
         "Tidak. Aplikasi hanya menampilkan foto yang tampilannya paling serupa. Label Normal atau Pneumonia milik foto pembanding, bukan hasil pemeriksaan untuk fotomu."),
        ("Apa arti persentase kemiripan?",
         "Semakin tinggi, semakin mirip tampilan fotonya. Angka ini dipakai untuk mengurutkan, jadi bandingkan antarfoto pada satu pencarian. Angka ini bukan tingkat kepastian penyakit."),
        ("Kenapa hasilnya sering didominasi satu label?",
         "Foto-foto pembanding tidak seimbang jumlahnya, dengan lebih banyak yang berlabel Pneumonia. Wajar bila label itu lebih sering muncul."),
        ("Apakah fotoku disimpan?",
         "Aplikasi tidak menyimpan fotomu ke disk atau basis data. Foto hanya diproses selama kamu memakai aplikasi. Tetap hindari mengunggah foto yang memuat nama atau identitas pasien."),
        ("Kenapa pencarian pertama agak lama?",
         "Saat pertama kali dipakai, aplikasi menyiapkan komponen pencariannya dulu. Pencarian berikutnya jauh lebih cepat.")
    ]
    for q, a in faqs:
        with st.expander(q):
            st.write(a)
    st.button("Mulai cari rontgen", type="primary", key="g_go", on_click=goto, args=("search",))


# ---------------------------------------------------------------- tentang
def page_about() -> None:
    html('<div class="ph"><h1>Tentang</h1><p>Latar belakang aplikasi ini.</p></div>')
    team = f"<p style='margin-top:.7rem'><b>Penyusun:</b> {TEAM}</p>" if TEAM else ""
    html(f"""
    <div class="row3" style="margin-top:.4rem;grid-template-columns:1.6fr 1fr">
      <div class="card">{tile("search", "b")}<h3>{APP_NAME}</h3>
        <p>Aplikasi pencarian foto rontgen dada berdasarkan kemiripan tampilan (Content-Based Medical Image Retrieval).</p>
        <p style="margin-top:.8rem"><b style="color:var(--ink)">Judul penelitian:</b> {PROJECT_TITLE}</p>
        <p style="margin-top:.7rem">{COURSE}.</p>{team}</div>
      <div class="card">{tile("book", "t")}<h3>Sumber data</h3>
        <p>Foto pembanding berasal dari dataset publik Chest X-Ray Images (Pneumonia) oleh Kermany dkk. (2018).</p></div>
    </div>
    <div style="height:1.2rem"></div>
    """)
    note("<b>Disclaimer:</b> dibuat untuk tujuan akademik. Bukan alat diagnosis klinis.")


# ---------------------------------------------------------------- main
def main() -> None:
    st.set_page_config(page_title=f"{APP_NAME}: cari rontgen dada yang mirip", page_icon="🫁", layout="wide",
                       initial_sidebar_state="collapsed")
    st.session_state.setdefault("page", "home")
    st.markdown(CSS, unsafe_allow_html=True)
    try:
        index = core.load_index()
    except Exception as e:
        index = None
        st.error(f"Basis data gagal dimuat: {e}")
    core.warmup(index)
    header()
    page = st.session_state["page"]
    if page == "home":
        page_home()
    elif page == "search":
        page_search(index)
    elif page == "history":
        page_history()
    elif page == "guide":
        page_guide()
    else:
        page_about()
    html(f'<div class="foot">{APP_NAME} dibuat untuk tujuan akademik. Bukan alat diagnosis dan tidak menggantikan pemeriksaan tenaga kesehatan.</div>')


if __name__ == "__main__":
    main()
