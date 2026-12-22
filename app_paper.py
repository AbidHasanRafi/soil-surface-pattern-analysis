"""Streamlit app: the paper's scale-pattern analysis, live, beside the trained soil model (English / Bangla).

Run locally:  python -m streamlit run app_paper.py
Uses surface_analysis.py (paper method, no training) and soil_model.py (trained MobileNetV3-Small).
The original classifier app stays in app.py.
"""
import base64
import hashlib
import html
import inspect
import io
import os
import time
from datetime import datetime

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

import soil_model
import surface_analysis as sa

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("SOIL_MODEL_DIR", os.path.join(HERE, "models"))
HEX = {"Gravel": "#2b5fb8", "Sand": "#e64b35", "Silt-Clay": "#00a087"}  # same colours as the paper's figures
soil_model.CLASS_COLORS.update({k: tuple(int(v[i:i + 2], 16) for i in (1, 3, 5)) for k, v in HEX.items()})
INK, MUTED = "#1a1a1a", "#6b625b"
HOT = LinearSegmentedColormap.from_list("hot2", ["#f5f4f1", "#fce3bf", "#f8b77c", "#ee6f45", "#dc3b30", "#9c2350", "#3a1440"])
DIV = LinearSegmentedColormap.from_list("div2", ["#a82a1a", "#f0957c", "#f1f0ee", "#7fa6dd", "#173f86"])  # red finer, blue gravel

# ---------- translations (English, Bangla) ----------
TEXT = {
    "title": ("Soil Surface Pattern Analysis", "মাটির উপরিতলের প্যাটার্ন বিশ্লেষণ"),
    "subtitle": ("Reads the grain pattern in a top-down photo and says how far the answer can be trusted.",
                 "ওপর থেকে তোলা ছবিতে কণার প্যাটার্ন পড়ে এবং উত্তরটি কতটা নির্ভরযোগ্য তা জানায়।"),
    "tab_cam": ("Camera", "ক্যামেরা"), "tab_up": ("Upload", "আপলোড"),
    "cam_tip": ("Hold the phone 20–30 cm above the soil, pointing straight down, and keep it still. "
                "The Upload tab gives sharper photos on most phones.",
                "ফোনটি মাটির ২০–৩০ সেমি ওপরে সোজা নিচের দিকে স্থিরভাবে ধরুন। "
                "বেশির ভাগ ফোনে আপলোড ট্যাব থেকে আরও স্পষ্ট ছবি পাওয়া যায়।"),
    "up_tip": ("Select one or more photos. On a phone, this can also open the camera app.",
               "এক বা একাধিক ছবি নির্বাচন করুন। ফোনে এখান থেকে ক্যামেরা অ্যাপও খোলা যায়।"),
    "cam_label": ("Take a photo", "ছবি তুলুন"), "up_label": ("Soil photos", "মাটির ছবি"),
    "empty": ("Take a photo or upload one to begin.", "শুরু করতে একটি ছবি তুলুন বা আপলোড করুন।"),
    "analysing": ("Analysing…", "বিশ্লেষণ চলছে…"),
    "h_not": ("Not gravel", "নুড়ি নয়"), "h_gravel": ("Reads as gravel", "নুড়ি বলে মনে হচ্ছে"),
    "likely": ("likely {c}", "সম্ভবত {c}"),
    "st_ok": ("Reliable", "নির্ভরযোগ্য"), "st_check": ("Check by eye", "চোখে দেখে যাচাই করুন"),
    "st_retake": ("Retake photo", "আবার ছবি তুলুন"), "st_size": ("Photo too small", "ছবি খুব ছোট"),
    "why_ok": ("Blur is very unlikely to cause this answer, because it pushes soil towards gravel. "
               "The sand or silt-clay split is less certain.",
               "ঝাপসার কারণে এই উত্তর আসার সম্ভাবনা খুব কম, কারণ ঝাপসা হলে মাটি নুড়ির দিকে সরে যায়। "
               "বালি না পলি-কাদা, সেই ভাগটি তুলনামূলক কম নিশ্চিত।"),
    "why_check": ("The photo passes the sharpness check, but slight blur can still make fine soil look like gravel. Confirm by eye.",
                  "ছবিটি স্পষ্টতার পরীক্ষায় উত্তীর্ণ, তবে সামান্য ঝাপসা হলেও সূক্ষ্ম মাটি নুড়ির মতো দেখাতে পারে। চোখে দেখে নিশ্চিত করুন।"),
    "why_retake": ("The photo has little fine detail. It may be blurred fine soil, so do not accept gravel from this photo.",
                   "ছবিতে সূক্ষ্ম বিবরণ কম। এটি ঝাপসা সূক্ষ্ম মাটিও হতে পারে, তাই এই ছবি থেকে নুড়ি ধরে নেবেন না।"),
    "why_size": ("The photo is smaller than those in the study ({w} × {h} px), so its pixel scale differs. Use the Upload tab for a larger photo.",
                 "ছবিটি গবেষণার ছবির চেয়ে ছোট ({w} × {h} px), তাই এর পিক্সেল স্কেল আলাদা। বড় ছবির জন্য আপলোড ট্যাব ব্যবহার করুন।"),
    "m_S": ("Scale slope S", "স্কেল ঢাল S"), "m_C": ("Fine contrast C", "সূক্ষ্ম কনট্রাস্ট C"),
    "m_sharp": ("Sharpness", "স্পষ্টতা"), "m_flip": ("Blur to misread", "ভুল পড়ার ঝাপসা মাত্রা"),
    "finer": ("Finer soil", "সূক্ষ্ম মাটি"),
    "gauge": ("Bars show where 90% of the study photos fall.", "দাগগুলো দেখায় গবেষণার ৯০% ছবি কোথায় পড়ে।"),
    "agree": ("Trained model agrees: {c}, {p}", "প্রশিক্ষিত মডেলও একমত: {c}, {p}"),
    "differ": ("Trained model differs: {c}, {p}. Check by eye.", "প্রশিক্ষিত মডেল ভিন্ন বলছে: {c}, {p}। চোখে দেখে যাচাই করুন।"),
    "t_pattern": ("Pattern", "প্যাটার্ন"), "t_blur": ("Blur test", "ঝাপসা পরীক্ষা"), "t_maps": ("Maps", "মানচিত্র"), "t_model": ("Model", "মডেল"),
    "p_cap": ("Variation at each scale. It rises to the right for gravel and falls for finer soil. Shaded bands are the middle half of the study photos.",
              "প্রতিটি স্কেলে উজ্জ্বলতার তারতম্য। নুড়ির ক্ষেত্রে ডান দিকে বাড়ে, সূক্ষ্ম মাটির ক্ষেত্রে কমে। ছায়াযুক্ত অংশ গবেষণার মাঝের অর্ধেক ছবি।"),
    "x_scale": ("Scale (px)", "স্কেল (px)"), "y_energy": ("Relative energy (log2)", "আপেক্ষিক শক্তি (log2)"),
    "this": ("This photo", "এই ছবি"),
    "b_slider": ("Added blur (px)", "যোগ করা ঝাপসা (px)"),
    "b_now": ("With {b} px of blur, S = {s}: {a}", "{b} px ঝাপসায় S = {s}: {a}"),
    "b_flip": ("This photo would be misread as gravel after about {b} px of blur.", "প্রায় {b} px ঝাপসা হলে এই ছবিকে ভুলভাবে নুড়ি পড়া হবে।"),
    "b_never": ("This photo is not misread at any blur level tested (up to 1.6 px).", "পরীক্ষিত কোনো ঝাপসা মাত্রাতেই (১.৬ px পর্যন্ত) এই ছবি ভুল পড়া হয় না।"),
    "b_gravel": ("This photo already reads as gravel. Blur only raises S further, so this test cannot confirm gravel.",
                 "এই ছবি আগেই নুড়ি হিসেবে পড়া হয়েছে। ঝাপসা S-কে আরও বাড়ায়, তাই এই পরীক্ষা নুড়ি নিশ্চিত করতে পারে না।"),
    "crop": ("Analysed centre, 256 × 256 px", "বিশ্লেষিত মাঝের অংশ, 256 × 256 px"),
    "fine": ("Fine variation, 2–8 px", "সূক্ষ্ম তারতম্য, 2–8 px"), "coarse": ("Coarse variation, 16–32 px", "মোটা তারতম্য, 16–32 px"),
    "local": ("Local slope: blue reads as gravel, red as finer", "স্থানীয় ঢাল: নীল নুড়ি, লাল সূক্ষ্ম মাটি"),
    "grad": ("Edge strength", "প্রান্তের তীব্রতা"), "shadow": ("Shadows between grains", "কণার মাঝের ছায়া"),
    "evidence": ("Evidence image", "প্রমাণ চিত্র"),
    "speed": ("Pattern analysis {a} ms, trained model {b} ms", "প্যাটার্ন বিশ্লেষণ {a} ms, প্রশিক্ষিত মডেল {b} ms"),
    "actual": ("Actual material", "প্রকৃত উপাদান"),
    "settings": ("Settings", "সেটিংস"), "heatmap": ("Show model heatmap", "মডেলের হিটম্যাপ দেখান"),
    "heatmap_cap": ("Heatmap (red = most influential)", "হিটম্যাপ (লাল = সবচেয়ে প্রভাবশালী)"),
    "patch": ("Model patch map", "মডেলের অংশভিত্তিক মানচিত্র"), "off": ("Off", "বন্ধ"), "photo": ("Photo", "ছবি"),
    "log": ("Test log", "পরীক্ষার লগ"), "download": ("Download CSV", "CSV ডাউনলোড"), "clear": ("Clear log", "লগ মুছুন"),
    "log_tip": ("Select the actual material on each photo to see how often each answer is right.",
                "প্রতিটি উত্তর কতবার সঠিক তা দেখতে প্রতিটি ছবিতে প্রকৃত উপাদান নির্বাচন করুন।"),
    "r_not": ("\"Not gravel\" answers right", "\"নুড়ি নয়\" উত্তর সঠিক"), "r_gravel": ("\"Gravel\" answers right", "\"নুড়ি\" উত্তর সঠিক"),
    "r_model": ("Trained model right", "প্রশিক্ষিত মডেল সঠিক"), "of": ("{a} of {b}", "{b}টির মধ্যে {a}টি"),
    "about": ("About the method", "পদ্ধতি সম্পর্কে"),
    "about_txt": ("The pattern analysis uses no training. It measures how brightness variation changes from 2 to 32 px. "
                  "The slope S is a simplified form of the wavelet energy index of Shin and Hryciw (2004).\n\n"
                  "In the study (3,379 photos), blur made fine soil read as gravel, and almost never the reverse. "
                  "Strong image noise or a much greater camera distance can make gravel read as finer soil.\n\n"
                  "This is a screening aid. It does not measure grain size and does not replace a sieve test. "
                  "The trained model gives one of its three labels to any image. The log is kept only for this browser session.",
                  "প্যাটার্ন বিশ্লেষণে কোনো প্রশিক্ষণ লাগে না। এটি ২ থেকে ৩২ px স্কেলে উজ্জ্বলতার তারতম্য কীভাবে বদলায় তা মাপে। "
                  "ঢাল S হলো Shin ও Hryciw (2004)-এর ওয়েভলেট শক্তি সূচকের একটি সরল রূপ।\n\n"
                  "গবেষণায় (৩,৩৭৯টি ছবি) ঝাপসা হলে সূক্ষ্ম মাটি নুড়ি হিসেবে পড়া হয়েছে, উল্টোটা প্রায় কখনোই হয়নি। "
                  "ছবিতে বেশি নয়েজ থাকলে বা অনেক দূর থেকে তুললে নুড়ি সূক্ষ্ম মাটি বলে মনে হতে পারে।\n\n"
                  "এটি প্রাথমিক যাচাইয়ের সহায়ক। এটি কণার আকার মাপে না এবং চালনি পরীক্ষার বিকল্প নয়। "
                  "প্রশিক্ষিত মডেল যেকোনো ছবিকেই তার তিনটি লেবেলের একটি দেয়। লগ শুধু এই ব্রাউজার সেশনে থাকে।"),
    "read_err": ("This file could not be read as an image", "ফাইলটি ছবি হিসেবে পড়া যায়নি"),
    "tiny": ("This photo is too small to analyse ({e})", "ছবিটি বিশ্লেষণের জন্য খুব ছোট ({e})"), "missing": ("Model files not found", "মডেল ফাইল পাওয়া যায়নি"),
}
CLASS_NAME = {"Gravel": ("Gravel", "নুড়ি"), "Sand": ("Sand", "বালি"), "Silt-Clay": ("Silt-Clay", "পলি-কাদা"), "Other": ("Other", "অন্যান্য")}
LOG_COLS = {"image": ("Image", "ছবি"), "S": ("S", "S"), "rule_answer": ("Pattern", "প্যাটার্ন"), "rule_status": ("Status", "অবস্থা"),
            "model_prediction": ("Model", "মডেল"), "actual": ("Actual", "প্রকৃত")}
STATUS = {"ok": ("#0b6b58", "#e3f4f0", "check_circle"), "check": ("#8a5a00", "#fdf1d8", "visibility"),
          "retake": ("#a82a1a", "#fdeae6", "photo_camera"), "size": ("#a82a1a", "#fdeae6", "photo_size_select_small")}
BN_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")

st.set_page_config(page_title="Soil Surface Pattern Analysis", page_icon=":material/grain:", layout="centered",
                   initial_sidebar_state="collapsed")
st.markdown("""
<style>
.block-container {padding: 1rem .9rem 3rem; max-width: 720px;}
[data-testid="stHeader"] {background: transparent;}
.st-key-topbar [data-testid="stHorizontalBlock"] {flex-wrap: nowrap !important; align-items: center; gap: .6rem;}
.st-key-topbar [data-testid="stColumn"] {min-width: 0 !important;}
.st-key-topbar [data-testid="stColumn"]:last-child {flex: 0 0 auto !important; width: auto !important;}
.st-key-topbar {margin-bottom: .4rem;}
[class*="st-key-pair_"] [data-testid="stHorizontalBlock"] {flex-wrap: nowrap !important; gap: .5rem;}
[class*="st-key-pair_"] [data-testid="stColumn"] {min-width: 0 !important;}
.hdr-title {font-size: 1.12rem; font-weight: 650; line-height: 1.3; color: #2B2622;}
.hdr-sub {font-size: .8rem; color: #6b625b; margin-top: 2px; line-height: 1.4;}
p.tip {font-size: .8rem !important; color: #6b625b; margin: 0 0 .5rem !important; line-height: 1.45;}
.fname {font-size: .76rem; color: #6b625b; margin-bottom: 6px; overflow-wrap: anywhere;}
.res {display: flex; gap: 12px; align-items: flex-start;}
.res img {width: 72px; height: 72px; object-fit: cover; border-radius: 8px; flex: none;}
.res-main {flex: 1; min-width: 0;}
.res-row {display: flex; align-items: baseline; gap: 4px 8px; flex-wrap: wrap;}
.res-label {font-size: 1.08rem; font-weight: 650; color: #2B2622;}
.res-sub {font-size: .84rem; color: #4a423c;}
.pill {margin-left: auto; font-size: .74rem; font-weight: 600; padding: 2px 9px; border-radius: 999px; white-space: nowrap;}
.why {font-size: .78rem; color: #4a423c; margin-top: 4px; line-height: 1.45;}
.sw {display: inline-block; width: 9px; height: 9px; border-radius: 3px; margin-right: 5px; vertical-align: 0;}
.tiles {display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin: 12px 0 0;}
.tile {background: #F6F3EF; border-radius: 8px; padding: 6px 8px; min-width: 0;}
.tile .k {font-size: .68rem; color: #6b625b; line-height: 1.25;}
.tile .v {font-size: .98rem; font-weight: 650; color: #2B2622; font-variant-numeric: tabular-nums; margin-top: 2px;}
@media (max-width: 480px) {.tiles {grid-template-columns: repeat(2, 1fr);}}
.gauge {position: relative; height: 44px; margin: 14px 2px 0;}
.gauge .axis {position: absolute; left: 0; right: 0; top: 25px; height: 1px; background: #cfc8c0;}
.gauge .rng {position: absolute; top: 21px; height: 9px; border-radius: 5px; opacity: .38;}
.gauge .zero {position: absolute; top: 14px; height: 23px; border-left: 1.5px dashed #6b625b;}
.gauge .pt {position: absolute; top: 18px; width: 15px; height: 15px; margin-left: -7.5px; border-radius: 50%; background: #1a1a1a; border: 2px solid #fff; box-shadow: 0 0 0 1px #1a1a1a;}
.gauge .t {position: absolute; top: 0; font-size: .72rem; font-weight: 600;}
p.gnote {font-size: .72rem !important; color: #6b625b; margin: 0 !important;}
.model {font-size: .78rem; margin-top: 8px; padding-top: 8px; border-top: 1px solid #EEE9E3; color: #4a423c;}
.bars {margin: 2px 0 8px;}
.bar-row {display: flex; align-items: center; gap: 8px; font-size: .78rem; margin: 4px 0; color: #4a423c;}
.bar-row .n {width: 66px; flex: none;}
.bar-row .b {flex: 1; height: 6px; background: #EEE9E3; border-radius: 3px; overflow: hidden;}
.bar-row .f {display: block; height: 100%; border-radius: 3px;}
.bar-row .p {width: 50px; text-align: right; flex: none; font-variant-numeric: tabular-nums;}
.legend {display: flex; gap: 4px 14px; flex-wrap: wrap; font-size: .76rem; color: #4a423c;}
</style>
""", unsafe_allow_html=True)

# ---------- language ----------
if "lang" not in st.session_state:
    q = st.query_params.get("lang", "en")
    st.session_state.lang = q if q in ("en", "bn") else "en"
    st.session_state.lang_prev = st.session_state.lang


def _keep_lang():
    if st.session_state.lang is None:
        st.session_state.lang = st.session_state.lang_prev
    st.session_state.lang_prev = st.session_state.lang
    st.query_params["lang"] = st.session_state.lang


def li():
    return 1 if st.session_state.get("lang") == "bn" else 0


def t(key, **kw):
    s = TEXT[key][li()]
    return s.format(**kw) if kw else s


def cname(c):
    return CLASS_NAME.get(c, (c, c))[li()]


def num(s):
    return str(s).translate(BN_DIGITS) if li() else str(s)


def sgn(v, d=2):
    return num(f"{v:+.{d}f}".replace("-", "−"))


def pct(v):
    return num(f"{v:.1%}")


def answer(s):
    return t("h_gravel") if s > 0 else t("h_not")


# ---------- computation (cached per photo) ----------
@st.cache_resource(show_spinner=False)
def get_classifier(model_dir):
    return soil_model.SoilClassifier(model_dir, only="lightest")


@st.cache_data(max_entries=200, show_spinner=False)
def pattern(data):
    grey, size = sa.load_grey(data)
    crop = sa.centre(grey)
    t0 = time.perf_counter()
    r = sa.measure(crop)
    group, status = sa.decide(r, max(size))
    ms = (time.perf_counter() - t0) * 1e3
    curve, flip = sa.blur_curve(crop)
    im = Image.fromarray(crop)
    im.thumbnail((160, 160))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return dict(r, group=group, status=status, ms=ms, curve=curve, flip=flip, crop=crop, size=size,
                used=grey.shape[::-1], thumb=base64.b64encode(buf.getvalue()).decode())


@st.cache_data(max_entries=200, show_spinner=False)
def model_run(data, want_cam, grid, model_key):
    arr = clf.load(io.BytesIO(data))
    t0 = time.perf_counter()
    p = clf.predict(arr, archs)
    ms = (time.perf_counter() - t0) * 1e3
    cam = clf.overlay(arr, clf.gradcam(arr, archs, int(p.argmax()))) if want_cam else None
    return arr, p, ms, cam, clf.patch_map(arr, archs, grid)[1] if grid > 1 else None


def paint(a, cmap, lo, hi):
    return (cmap(np.clip((a - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8)


@st.cache_data(max_entries=60, show_spinner=False)
def map_images(data):
    crop = pattern(data)["crop"]
    m = sa.maps(crop)
    sh = np.repeat(crop[..., None], 3, 2)
    sh[m["shadow"]] = (sh[m["shadow"]] * .35 + np.array([156, 35, 80]) * .65).astype(np.uint8)
    return dict(crop=crop, local=paint(m["slope"], DIV, -1.2, 1.2), fine=paint(m["fine"], HOT, .5, 3.6),
                coarse=paint(m["coarse"], HOT, .5, 3.6), grad=paint(m["gradient"], HOT, 0, 25), shadow=sh)


@st.cache_data(max_entries=60, show_spinner=False)
def evidence_png(data, name, pred, conf, stamp):
    """One-page record of the analysis (English), 300 dpi, for reports and the paper."""
    from matplotlib.figure import Figure
    r, m = pattern(data), map_images(data)
    f = Figure(figsize=(7.16, 2.8), facecolor="w")
    font = dict(fontsize=8, fontweight="bold")
    for i, (im, ttl) in enumerate(((m["crop"], "Analysed centre"), (m["local"], "Local slope S"))):
        a = f.add_axes([.015 + i * .215, .27, .2, .2 * 7.16 / 2.8])
        a.imshow(im, cmap="gray", vmin=0, vmax=255)
        a.set(xticks=[], yticks=[])
        a.set_title(ttl, **font)
    a = f.add_axes([.505, .27, .2, .511])
    for k in HEX:
        q = np.array(sa.SIGNATURE[k])
        a.fill_between(range(5), q[0], q[2], color=HEX[k], alpha=.16, lw=0)
        a.plot(range(5), q[1], color=HEX[k], lw=1.1, label=k)
    a.plot(range(5), r["signature"], color=INK, marker="o", ms=4, lw=1.8, label="This photo")
    a.set_xticks(range(5), sa.SCALES)
    a.set_ylim(-2.6, 3.9)
    a.set_title("Energy by scale", **font)
    a.set_xlabel("Scale (px)", fontsize=7.5)
    a.set_ylabel("Relative energy (log$_2$)", fontsize=7.5)
    a.legend(fontsize=5.6, frameon=False, ncol=2, loc="upper center", columnspacing=.9, handlelength=1.4)
    b = f.add_axes([.785, .27, .2, .511])
    b.axhline(0, color=INK, ls="--", lw=.9)
    b.plot(sa.BLUR_STEPS, r["curve"], color="#7b3fa0", lw=1.8)
    if r["flip"] is not None:
        b.plot([r["flip"]], [0], "o", color="#e64b35", ms=5)
    b.set_title("S with added blur", **font)
    b.set_xlabel("Added blur (px)", fontsize=7.5)
    b.set_ylabel("Scale slope S", fontsize=7.5)
    for x in (a, b):
        x.tick_params(labelsize=6.5, direction="in", top=True, right=True)
    head = "Reads as gravel" if r["S"] > 0 else f"Not gravel, likely {r['group'].lower()}"
    f.text(.015, .91, f"{head}  |  {TEXT['st_' + r['status']][0]}", fontsize=9.5, fontweight="bold")
    flip = "n/a" if r["S"] > 0 else "none to 1.6 px" if r["flip"] is None else f"{r['flip']:.2f} px"
    f.text(.015, .105, f"S = {r['S']:+.2f}    C = {r['C']:+.2f}    sharpness = {r['sharpness']:.2f}    blur to misread = {flip}    "
           f"trained model: {pred} ({conf:.1%})".replace("-", "−").replace("Silt−Clay", "Silt-Clay"), fontsize=7.4)
    f.text(.015, .035, f"{name[:60]}    photo {r['size'][0]} x {r['size'][1]} px, analysed at {r['used'][0]} x {r['used'][1]} px    "
           f"{stamp}    pattern analysis {r['ms']:.1f} ms", fontsize=6.2, color="#555555")
    buf = io.BytesIO()
    f.savefig(buf, format="png", dpi=300)
    return buf.getvalue()


# ---------- charts ----------
def axis(title, **kw):
    return alt.Axis(title=title, labelFontSize=11, titleFontSize=11, titleFontWeight=600, labelColor=MUTED, titleColor="#4a423c",
                    gridColor="#EEE9E3", domainColor="#cfc8c0", tickColor="#cfc8c0", **kw)


def signature_chart(r):
    names = {k: cname(k) for k in HEX}
    ref = pd.DataFrame([dict(x=str(s), lo=q[0][i], y=q[1][i], hi=q[2][i], k=names[k])
                        for k, q in sa.SIGNATURE.items() for i, s in enumerate(sa.SCALES)])
    me = pd.DataFrame(dict(x=[str(s) for s in sa.SCALES], y=r["signature"], k=t("this")))
    order = [t("this")] + list(names.values())
    color = alt.Color("k:N", scale=alt.Scale(domain=order, range=[INK] + list(HEX.values())),
                      legend=alt.Legend(title=None, orient="top", labelFontSize=11, columns=4, symbolType="stroke", symbolStrokeWidth=3, symbolOpacity=1))
    x = alt.X("x:O", sort=[str(s) for s in sa.SCALES], axis=axis(t("x_scale"), labelAngle=0))
    y = alt.Y("y:Q", axis=axis(t("y_energy"), tickCount=5))
    tip = [alt.Tooltip("k:N", title=" "), alt.Tooltip("x:O", title="px"), alt.Tooltip("y:Q", title="log2", format="+.2f")]
    band = alt.Chart(ref).mark_area(opacity=.13).encode(x=x, y=alt.Y("lo:Q", axis=axis(t("y_energy"), tickCount=5)), y2="hi:Q", color=color)
    med = alt.Chart(ref).mark_line(strokeWidth=1.6).encode(x=x, y=y, color=color, tooltip=tip)
    mine = alt.Chart(me).mark_line(strokeWidth=3, point=alt.OverlayMarkDef(size=70, filled=True)).encode(x=x, y=y, color=color, tooltip=tip)
    return (band + med + mine).properties(height=230)


def blur_chart(r, now):
    d = pd.DataFrame(dict(b=sa.BLUR_STEPS, s=r["curve"]))
    d["a"] = [answer(v) for v in d.s]
    lo, hi = min(d.s.min(), 0) - .15, max(d.s.max(), 0) + .15
    x = alt.X("b:Q", scale=alt.Scale(domain=[0, 1.6]), axis=axis(t("b_slider"), tickCount=5))
    y = alt.Y("s:Q", scale=alt.Scale(domain=[lo, hi], nice=False), axis=axis(t("m_S"), tickCount=5))
    tip = [alt.Tooltip("b:Q", title="px", format=".1f"), alt.Tooltip("s:Q", title="S", format="+.2f"), alt.Tooltip("a:N", title=" ")]
    zone = alt.Chart(pd.DataFrame([dict(y1=0, y2=hi, c=HEX["Gravel"]), dict(y1=lo, y2=0, c=HEX["Sand"])])).mark_rect(opacity=.07).encode(
        y="y1:Q", y2="y2:Q", color=alt.Color("c:N", scale=None))
    lab = alt.Chart(pd.DataFrame([dict(b=1.58, s=hi, k=cname("Gravel"), c=HEX["Gravel"])])).mark_text(align="right", baseline="top", dy=5, fontSize=11, fontWeight=600).encode(
        x=x, y=y, text="k:N", color=alt.Color("c:N", scale=None))
    lab2 = alt.Chart(pd.DataFrame([dict(b=1.58, s=lo, k=t("finer"), c=HEX["Sand"])])).mark_text(align="right", baseline="bottom", dy=-5, fontSize=11, fontWeight=600).encode(
        x=x, y=y, text="k:N", color=alt.Color("c:N", scale=None))
    zero = alt.Chart(pd.DataFrame(dict(s=[0]))).mark_rule(strokeDash=[5, 4], color=MUTED).encode(y="s:Q")
    line = alt.Chart(d).mark_line(strokeWidth=2.5, color=INK).encode(x=x, y=y)
    dots = alt.Chart(d).mark_point(size=130, opacity=0, filled=True).encode(x=x, y=y, tooltip=tip)
    dot = alt.Chart(d[(d.b - now).abs() < .05]).mark_point(size=120, filled=True, color=INK, stroke="white", strokeWidth=1.5, opacity=1).encode(x=x, y=y, tooltip=tip)
    return (zone + zero + line + dots + dot + lab + lab2).properties(height=210)


@st.fragment
def blur_panel(key, r):
    b = st.slider(t("b_slider"), 0.0, 1.6, 0.0, 0.1, format="%.1f", key=f"blur_{key}")
    s = r["curve"][sa.BLUR_STEPS.index(round(b, 1))]
    with st.container(key=f"pair_blur_{key}"):
        c1, c2 = st.columns([2, 3], vertical_alignment="center")
        c1.image(sa.blur(r["crop"], b).clip(0, 255).astype(np.uint8), width="stretch")
        c2.altair_chart(blur_chart(r, b), width="stretch")
    st.markdown(f"<p class='tip'><b>{t('b_now', b=num(f'{b:.1f}'), s=sgn(s), a=answer(s))}</b><br>"
                + (t("b_gravel") if r["S"] > 0 else t("b_never") if r["flip"] is None else t("b_flip", b=num(f"{r['flip']:.1f}"))) + "</p>",
                unsafe_allow_html=True)


def gauge(r):
    pos = lambda v: (min(max(v, -1.6), 1.6) + 1.6) / 3.2 * 100
    rng = lambda k, c: f"<span class='rng' style='left:{pos(sa.S_RANGE[k][0]):.1f}%;width:{pos(sa.S_RANGE[k][1]) - pos(sa.S_RANGE[k][0]):.1f}%;background:{c}'></span>"
    return (f"<div class='gauge'><span class='t' style='left:0;color:{HEX['Sand']}'>{t('finer')}</span>"
            f"<span class='t' style='left:50%;transform:translateX(-50%);color:{MUTED}'>S = {num(0)}</span>"
            f"<span class='t' style='right:0;color:{HEX['Gravel']}'>{cname('Gravel')}</span><span class='axis'></span>"
            f"{rng('finer', HEX['Sand'])}{rng('Gravel', HEX['Gravel'])}<span class='zero' style='left:50%'></span>"
            f"<span class='pt' style='left:{pos(r['S']):.1f}%'></span></div><p class='gnote'>{t('gauge')}</p>")


# ---------- header ----------
with st.container(key="topbar"):
    c_title, c_lang = st.columns([5, 2], vertical_alignment="center")
    with c_lang:
        st.segmented_control("Language", ["en", "bn"], key="lang", on_change=_keep_lang,
                             format_func=lambda x: "EN" if x == "en" else "বাংলা", label_visibility="collapsed")
    with c_title:
        st.markdown(f"<div class='hdr-title'>{t('title')}</div><div class='hdr-sub'>{t('subtitle')}</div>", unsafe_allow_html=True)

try:
    clf = get_classifier(MODEL_DIR)
except FileNotFoundError as e:
    st.error(f"{t('missing')}: {e}", icon=":material/error:")
    st.stop()
archs = list(clf.models)
log = st.session_state.setdefault("paper_log", {})

# ---------- input ----------
tab_cam, tab_up = st.tabs([f":material/photo_camera: {t('tab_cam')}", f":material/upload: {t('tab_up')}"], key="input_tabs")
with tab_cam:
    st.markdown(f"<p class='tip'>{t('cam_tip')}</p>", unsafe_allow_html=True)
    hi_res = {"resolution": "1080p"} if "resolution" in inspect.signature(st.camera_input).parameters else {}  # newer Streamlit only
    shot = st.camera_input(t("cam_label"), key="camera", label_visibility="collapsed", **hi_res)
with tab_up:
    st.markdown(f"<p class='tip'>{t('up_tip')}</p>", unsafe_allow_html=True)
    uploads = st.file_uploader(t("up_label"), type=["jpg", "jpeg", "png", "webp", "bmp"], accept_multiple_files=True,
                               key="uploads", label_visibility="collapsed")
with st.expander(t("settings"), icon=":material/tune:"):
    show_cam = st.toggle(t("heatmap"), value=False, key="heatmap")
    grid = st.segmented_control(t("patch"), [1, 2, 3], default=1, key="grid", format_func=lambda g: t("off") if g == 1 else num(f"{g}×{g}")) or 1

items = ([("camera", None, shot.getvalue())] if shot else []) + [("upload", u.name, u.getvalue()) for u in (uploads or [])]
if not items:
    st.info(t("empty"), icon=":material/info:")

# ---------- results ----------
seen = set()
for source, name, data in items:
    key = hashlib.md5(data).hexdigest()[:12]
    if key in seen:  # the same photo selected twice
        continue
    seen.add(key)
    try:
        with st.spinner(t("analysing")):
            r = pattern(data)
            arr, p, model_ms, cam_img, patch_img = model_run(data, show_cam, grid, clf.cfg.get("trained", ""))
    except ValueError as e:
        st.warning(f"{t('tiny', e=e)}: {name or ''}", icon=":material/error:")
        continue
    except OSError:  # not an image, or a damaged file
        st.warning(f"{t('read_err')}: {name or ''}", icon=":material/error:")
        continue
    label, conf = clf.classes[int(p.argmax())], float(p.max())
    if key not in log:
        now = datetime.now()
        log[key] = {"time": now.strftime("%Y-%m-%d %H:%M:%S"), "source": source, "image": name or f"camera_{now:%H%M%S}.jpg",
                    "width": r["size"][0], "height": r["size"][1], "analysed_width": r["used"][0], "analysed_height": r["used"][1],
                    "S": round(r["S"], 4), "C": round(r["C"], 4), "sharpness": round(r["sharpness"], 3),
                    "rule_answer": "Gravel" if r["S"] > 0 else "Not gravel", "rule_group": r["group"], "rule_status": r["status"],
                    "blur_to_misread_px": "" if r["flip"] is None else round(r["flip"], 2),
                    "model_prediction": label, "model_confidence": round(conf, 4),
                    "pattern_ms": round(r["ms"], 2), "model_ms": round(model_ms, 1), "actual": ""}
    row = log[key]

    with st.container(border=True):
        fg, bg, _ = STATUS[r["status"]]
        gravel = r["S"] > 0
        sub = "" if gravel else (f"<span class='res-sub'><span class='sw' style='background:{HEX[r['group']]}'></span>"
                                 f"{t('likely', c=cname(r['group']).lower())}</span>")
        flip = "–" if gravel else num("> 1.6 px") if r["flip"] is None else num(f"{r['flip']:.1f} px")
        tiles = "".join(f"<div class='tile'><div class='k'>{t(k)}</div><div class='v'>{v}</div></div>" for k, v in
                        (("m_S", sgn(r["S"])), ("m_C", sgn(r["C"])), ("m_sharp", num(f"{r['sharpness']:.1f}")), ("m_flip", flip)))
        same = label == r["group"]
        fn = f"<div class='fname'>{html.escape(row['image'])}</div>" if len(items) > 1 else ""
        st.markdown(
            f"{fn}<div class='res'><img src='data:image/jpeg;base64,{r['thumb']}' alt=''><div class='res-main'><div class='res-row'>"
            f"<span class='res-label'>{answer(r['S'])}</span>{sub}<span class='pill' style='color:{fg};background:{bg}'>{t('st_' + r['status'])}</span></div>"
            f"<div class='why'>{t('why_' + r['status'], w=num(r['size'][0]), h=num(r['size'][1]))}</div></div></div>"
            f"<div class='tiles'>{tiles}</div>{gauge(r)}"
            f"<div class='model'><span class='sw' style='background:{HEX[label]}'></span>{t('agree' if same else 'differ', c=cname(label), p=pct(conf))}</div>",
            unsafe_allow_html=True)

        tp, tb, tm, tc = st.tabs([t("t_pattern"), t("t_blur"), t("t_maps"), t("t_model")], key=f"tabs_{key}")
        with tp:
            st.altair_chart(signature_chart(r), width="stretch")
            st.markdown(f"<p class='tip'>{t('p_cap')}</p>", unsafe_allow_html=True)
        with tb:
            blur_panel(key, r)
        with tm:
            mi = map_images(data)
            for i, (a, b) in enumerate((("crop", "local"), ("fine", "coarse"), ("grad", "shadow"))):
                with st.container(key=f"pair_{key}_{i}"):
                    for col, k in zip(st.columns(2), (a, b)):
                        col.image(mi[k], caption=t(k), width="stretch")
        with tc:
            st.markdown("<div class='bars'>" + "".join(
                f"<div class='bar-row'><span class='n'>{cname(c)}</span><span class='b'><span class='f' style='width:{v * 100:.1f}%;background:{HEX[c]}'></span></span>"
                f"<span class='p'>{pct(v)}</span></div>" for c, v in sorted(zip(clf.classes, p), key=lambda z: -z[1])) + "</div>", unsafe_allow_html=True)
            if cam_img is not None:
                with st.container(key=f"pair_{key}_cam"):
                    c1, c2 = st.columns(2)
                    c1.image(arr, caption=t("photo"), width="stretch")
                    c2.image(cam_img, caption=t("heatmap_cap"), width="stretch")
            else:
                st.image(arr, caption=t("photo"), width="stretch")
            if patch_img is not None:
                st.image(patch_img, caption=t("patch"), width="stretch")
                st.markdown("<div class='legend'>" + "".join(f"<span><span class='sw' style='background:{HEX[c]}'></span>{cname(c)}</span>"
                                                             for c in clf.classes) + "</div>", unsafe_allow_html=True)

        actual = st.segmented_control(t("actual"), clf.classes + ["Other"], format_func=cname, key=f"actual_{key}")
        row["actual"] = actual or ""
        st.download_button(t("evidence"), lambda d=data, n=row["image"], l=label, c=conf, s=row["time"]: evidence_png(d, n, l, c, s),
                           f"evidence_{os.path.splitext(row['image'])[0]}.png", "image/png", icon=":material/download:",
                           key=f"ev_{key}", on_click="ignore")
        st.caption(t("speed", a=num(f"{row['pattern_ms']:.1f}"), b=num(f"{row['model_ms']:.0f}")))

# ---------- session test log ----------
if log:
    with st.expander(f"{t('log')} ({num(len(log))})", icon=":material/fact_check:", expanded=len(log) > 1):
        df = pd.DataFrame(log.values())
        ck = df[df.actual.isin(list(HEX))]  # "Other" is outside the three soil groups, so it is not scored
        if len(ck):
            gr = ck.actual == "Gravel"
            says = ck.rule_answer == "Gravel"
            tiles = "".join(f"<div class='tile'><div class='k'>{t(k)}</div><div class='v'>{t('of', a=num(int(a)), b=num(int(b))) if b else '–'}</div></div>"
                            for k, a, b in (("r_not", (~gr & ~says).sum(), (~says).sum()), ("r_gravel", (gr & says).sum(), says.sum()),
                                            ("r_model", (ck.model_prediction == ck.actual).sum(), len(ck))))
            st.markdown(f"<div class='tiles' style='grid-template-columns:repeat(3,1fr);margin:0 0 10px'>{tiles}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<p class='tip'>{t('log_tip')}</p>", unsafe_allow_html=True)
        view = df[list(LOG_COLS)].copy()
        view["S"] = view["S"].map(sgn)
        view["rule_answer"] = [answer(s) for s in df.S]
        view["rule_status"] = view["rule_status"].map(lambda s: t("st_" + s))
        for c in ("model_prediction", "actual"):
            view[c] = view[c].map(lambda v: cname(v) if v else "")
        st.dataframe(view.rename(columns={k: v[li()] for k, v in LOG_COLS.items()}), hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        c1.download_button(t("download"), df.to_csv(index=False).encode("utf-8-sig"), f"soil_pattern_log_{datetime.now():%Y%m%d_%H%M}.csv",
                           "text/csv", icon=":material/download:", width="stretch", on_click="ignore")
        if c2.button(t("clear"), icon=":material/delete:", width="stretch"):
            st.session_state.paper_log = {}
            st.rerun()

with st.expander(t("about"), icon=":material/info:"):
    st.markdown(t("about_txt"))
