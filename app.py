"""Streamlit app: classify soil surface photos as Gravel, Sand or Silt-Clay (English / Bangla).

Mobile-first, for testing on phones via Streamlit Community Cloud.
Run locally:  python -m streamlit run app.py
Model files (model_config.json + *.pth from the Kaggle export) go in ./models
"""
import base64
import hashlib
import io
import os
from datetime import datetime

import pandas as pd
import streamlit as st
from PIL import Image

from soil_model import CLASS_COLORS, SoilClassifier

MODEL_DIR = os.environ.get("SOIL_MODEL_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))
# "lightest" loads only the smallest model (MobileNetV3-Small, ~3 MB). SOIL_MODELS=all also offers the others.
LOAD = os.environ.get("SOIL_MODELS", "lightest")
PRETTY = {"mobilenet_v3_large": "MobileNetV3-Large", "mobilenet_v3_small": "MobileNetV3-Small",
          "efficientnet_b0": "EfficientNet-B0", "efficientnet_b1": "EfficientNet-B1", "efficientnet_b2": "EfficientNet-B2"}

# ---------- translations (English, Bangla) ----------
TEXT = {
    "title": ("Soil Surface Classifier", "মাটির উপরিতল শ্রেণিবিন্যাস"),
    "subtitle": ("Identify gravel, sand or silt-clay from a top-down photo of the soil surface.",
                 "মাটির উপরিতলের ওপর থেকে তোলা ছবি দেখে নুড়ি, বালি বা পলি-কাদা শনাক্ত করুন।"),
    "tab_cam": ("Camera", "ক্যামেরা"),
    "tab_up": ("Upload", "আপলোড"),
    "cam_tip": ("Hold the phone 20–30 cm above the soil, pointing straight down, in even light. "
                "Use the switch-camera button for the rear camera.",
                "ফোনটি মাটির ২০–৩০ সেমি ওপরে সোজা নিচের দিকে ধরুন এবং সমান আলোতে ছবি তুলুন। "
                "পেছনের ক্যামেরার জন্য ক্যামেরা পরিবর্তনের বোতাম ব্যবহার করুন।"),
    "cam_label": ("Take a photo", "ছবি তুলুন"),
    "up_tip": ("Select one or more photos. On a phone, this can also open the camera app for a sharper photo.",
               "এক বা একাধিক ছবি নির্বাচন করুন। ফোনে আরও স্পষ্ট ছবির জন্য এখান থেকে ক্যামেরা অ্যাপও খোলা যায়।"),
    "up_label": ("Soil photos", "মাটির ছবি"),
    "settings": ("Settings", "সেটিংস"),
    "model": ("Model", "মডেল"),
    "ensemble": ("Ensemble", "সমন্বিত"),
    "heatmap": ("Show heatmap", "হিটম্যাপ দেখান"),
    "heatmap_help": ("Highlights the areas that most influenced the result.",
                     "ফলাফলে সবচেয়ে বেশি প্রভাব ফেলা অংশগুলো চিহ্নিত করে।"),
    "patch": ("Patch map", "অংশভিত্তিক মানচিত্র"),
    "patch_help": ("Classifies each part of the photo separately. Useful for mixed surfaces.",
                   "ছবির প্রতিটি অংশ আলাদাভাবে শ্রেণিবিন্যাস করে। মিশ্র উপরিতলের জন্য উপযোগী।"),
    "off": ("Off", "বন্ধ"),
    "threshold": ("Low-confidence warning below", "যে আস্থার নিচে সতর্কবার্তা দেখাবে"),
    "empty": ("Take a photo or upload one to begin.", "শুরু করতে একটি ছবি তুলুন বা আপলোড করুন।"),
    "analysing": ("Analysing…", "বিশ্লেষণ চলছে…"),
    "low": ("Low confidence. The surface may be mixed, blurred or not one of the three trained classes. "
            "Try a closer, sharper photo.",
            "আস্থা কম। উপরিতলটি মিশ্র, ঝাপসা বা প্রশিক্ষিত তিনটি শ্রেণির বাইরে হতে পারে। "
            "আরও কাছ থেকে স্পষ্ট ছবি তুলে আবার চেষ্টা করুন।"),
    "view_photo": ("View photo", "ছবি দেখুন"),
    "photo": ("Photo", "ছবি"),
    "heatmap_cap": ("Heatmap (red = most influential)", "হিটম্যাপ (লাল = সবচেয়ে প্রভাবশালী)"),
    "actual": ("Actual material", "প্রকৃত উপাদান"),
    "other": ("Other", "অন্যান্য"),
    "correct": ("Correct", "সঠিক"),
    "wrong": ("Incorrect. Model predicted {pred}", "ভুল। মডেলের অনুমান: {pred}"),
    "log": ("Test log", "পরীক্ষার লগ"),
    "acc": ("Accuracy on checked photos: **{acc}** ({n} of {t} checked)",
            "যাচাইকৃত ছবিতে নির্ভুলতা: **{acc}** ({t}টির মধ্যে {n}টি যাচাই করা)"),
    "download": ("Download CSV", "CSV ডাউনলোড"),
    "clear": ("Clear log", "লগ মুছুন"),
    "about": ("About", "অ্যাপ সম্পর্কে"),
    "about_model": ("{name}: {params} M parameters, {mb} MB, test accuracy {acc}.",
                    "{name}: {params} মিলিয়ন প্যারামিটার, {mb} MB, পরীক্ষায় নির্ভুলতা {acc}।"),
    "about_note": ("The model only knows gravel, sand and silt-clay, so any other image still receives one of "
                   "these labels; check the confidence. The test log is kept only for this browser session, "
                   "so download it before closing the page.",
                   "মডেলটি শুধু নুড়ি, বালি ও পলি-কাদা চেনে, তাই অন্য যেকোনো ছবিও এদের একটি লেবেল পাবে; "
                   "আস্থার মান দেখে নিন। পরীক্ষার লগ শুধু এই ব্রাউজার সেশনে থাকে, তাই পেজ বন্ধ করার আগে "
                   "ডাউনলোড করে নিন।"),
    "read_err": ("Could not read the image", "ছবিটি পড়া যায়নি"),
    "missing": ("Model files not found", "মডেল ফাইল পাওয়া যায়নি"),
    "cols": (dict(time="Time", source="Source", image="Image", prediction="Prediction",
                  confidence="Confidence", actual="Actual"),
             dict(time="সময়", source="উৎস", image="ছবি", prediction="অনুমান",
                  confidence="আস্থা", actual="প্রকৃত")),
}
CLASS_NAME = {"Gravel": ("Gravel", "নুড়ি"), "Sand": ("Sand", "বালি"), "Silt-Clay": ("Silt-Clay", "পলি-কাদা"),
              "Other": ("Other", "অন্যান্য")}
CLASS_INFO = {
    "Gravel": ("Coarse particles larger than 4.75 mm (retained on the No. 4 sieve).",
               "৪.৭৫ মিমি-এর চেয়ে বড় মোটা কণা (No. 4 চালনিতে আটকে থাকে)।"),
    "Sand": ("Granular particles from 0.075 to 4.75 mm.", "০.০৭৫ থেকে ৪.৭৫ মিমি আকারের দানাদার কণা।"),
    "Silt-Clay": ("Fine particles smaller than 0.075 mm (passing the No. 200 sieve).",
                  "০.০৭৫ মিমি-এর চেয়ে ছোট সূক্ষ্ম কণা (No. 200 চালনি দিয়ে চলে যায়)।"),
}
BN_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")

st.set_page_config(page_title="Soil Surface Classifier", page_icon=":material/landscape:", layout="centered",
                   initial_sidebar_state="collapsed")
st.markdown("""
<style>
.block-container {padding: 1rem .9rem 3rem; max-width: 720px;}
[data-testid="stHeader"] {background: transparent;}
.st-key-topbar [data-testid="stHorizontalBlock"] {flex-wrap: nowrap !important; align-items: center; gap: .6rem;}
.st-key-topbar [data-testid="stColumn"] {min-width: 0 !important;}
.st-key-topbar [data-testid="stColumn"]:last-child {flex: 0 0 auto !important; width: auto !important;}
[class*="st-key-pair_"] [data-testid="stHorizontalBlock"] {flex-wrap: nowrap !important; gap: .5rem;}
[class*="st-key-pair_"] [data-testid="stColumn"] {min-width: 0 !important;}
.hdr-title {font-size: 1.12rem; font-weight: 650; line-height: 1.3; color: #2B2622;}
.hdr-sub {font-size: .8rem; color: #6b625b; margin-top: 2px; line-height: 1.4;}
p.tip {font-size: .8rem !important; color: #6b625b; margin: 0 0 .5rem !important; line-height: 1.45;}
.st-key-topbar {margin-bottom: .4rem;}
.res {display: flex; gap: 12px; align-items: center;}
.res img {width: 76px; height: 57px; object-fit: cover; border-radius: 8px; flex: none;}
.res-main {flex: 1; min-width: 0;}
.res-row {display: flex; align-items: center; gap: 8px;}
.sw {display: inline-block; width: 10px; height: 10px; border-radius: 3px; flex: none;}
.res-label {font-size: 1.08rem; font-weight: 650; color: #2B2622;}
.res-pct {margin-left: auto; font-size: .8rem; font-weight: 600; padding: 2px 9px; border-radius: 999px;
          background: #F6F3EF; color: #4a423c; white-space: nowrap;}
.res-info {font-size: .76rem; color: #6b625b; margin-top: 3px; line-height: 1.4;}
.bars {margin-top: 12px;}
.bar-row {display: flex; align-items: center; gap: 8px; font-size: .78rem; margin: 4px 0; color: #4a423c;}
.bar-row .n {width: 66px; flex: none;}
.bar-row .b {flex: 1; height: 6px; background: #EEE9E3; border-radius: 3px; overflow: hidden;}
.bar-row .f {display: block; height: 100%; border-radius: 3px;}
.bar-row .p {width: 46px; text-align: right; flex: none; font-variant-numeric: tabular-nums;}
.legend {display: flex; gap: 14px; flex-wrap: wrap; font-size: .76rem; color: #4a423c; margin-top: -4px;}
.legend .sw {margin-right: 5px; vertical-align: -1px;}
</style>
""", unsafe_allow_html=True)


# ---------- language ----------
if "lang" not in st.session_state:
    q = st.query_params.get("lang", "en")
    st.session_state.lang = q if q in ("en", "bn") else "en"
    st.session_state.lang_prev = st.session_state.lang


def _keep_lang():
    if st.session_state.lang is None:  # clicking the active option deselects it; keep the previous language
        st.session_state.lang = st.session_state.lang_prev
    st.session_state.lang_prev = st.session_state.lang
    st.query_params["lang"] = st.session_state.lang


def lang_idx():
    return 1 if st.session_state.get("lang") == "bn" else 0


def t(key, **kw):
    s = TEXT[key][lang_idx()]
    return s.format(**kw) if kw else s


def cname(c):
    return CLASS_NAME.get(c, (c, c))[lang_idx()]


def num(s):
    return s.translate(BN_DIGITS) if lang_idx() else s


def pct(v):
    return num(f"{v:.1%}")


def rgb(label):
    r, g, b = CLASS_COLORS.get(label, (120, 120, 120))
    return f"rgb({r},{g},{b})"


# ---------- model ----------
@st.cache_resource(show_spinner=False)
def get_classifier(model_dir, load):
    return SoilClassifier(model_dir, only=load)


@st.cache_data(max_entries=300, show_spinner=False)
def analyse(data, archs, want_cam, grid, model_key):
    """Cached per image + settings, so changing an option does not re-run the model on every image."""
    arr = clf.load(io.BytesIO(data))
    p = clf.predict(arr, list(archs))
    k = int(p.argmax())
    cam_img = clf.overlay(arr, clf.gradcam(arr, list(archs), k)) if want_cam else None
    patches = clf.patch_map(arr, list(archs), grid) if grid > 1 else None
    thumb = Image.fromarray(arr)
    thumb.thumbnail((240, 180))
    buf = io.BytesIO()
    thumb.save(buf, "JPEG", quality=80)
    return arr, p, cam_img, patches, base64.b64encode(buf.getvalue()).decode()


# ---------- header ----------
with st.container(key="topbar"):
    c_title, c_lang = st.columns([5, 2], vertical_alignment="center")
    with c_lang:
        st.segmented_control("Language", ["en", "bn"], key="lang", on_change=_keep_lang,
                             format_func=lambda x: "EN" if x == "en" else "বাংলা", label_visibility="collapsed")
    with c_title:
        st.markdown(f"<div class='hdr-title'>{t('title')}</div><div class='hdr-sub'>{t('subtitle')}</div>",
                    unsafe_allow_html=True)

try:
    clf = get_classifier(MODEL_DIR, LOAD)
except FileNotFoundError as e:
    st.error(f"{t('missing')}: {e}", icon=":material/error:")
    st.stop()
archs = list(clf.models)
log = st.session_state.setdefault("log", {})

# ---------- input: camera first, upload second ----------
tab_cam, tab_up = st.tabs([f":material/photo_camera: {t('tab_cam')}", f":material/upload: {t('tab_up')}"])
with tab_cam:
    st.markdown(f"<p class='tip'>{t('cam_tip')}</p>", unsafe_allow_html=True)
    shot = st.camera_input(t("cam_label"), label_visibility="collapsed")
with tab_up:
    st.markdown(f"<p class='tip'>{t('up_tip')}</p>", unsafe_allow_html=True)
    uploads = st.file_uploader(t("up_label"), type=["jpg", "jpeg", "png", "webp", "bmp"],
                               accept_multiple_files=True, label_visibility="collapsed")

# ---------- settings ----------
with st.expander(t("settings"), icon=":material/tune:"):
    if len(archs) > 1:
        choice = st.radio(t("model"), archs + ["ensemble"], horizontal=True,
                          format_func=lambda a: t("ensemble") if a == "ensemble" else PRETTY.get(a, a))
        use = archs if choice == "ensemble" else [choice]
    else:
        use = archs
    show_cam = st.toggle(t("heatmap"), value=False, help=t("heatmap_help"))
    grid = st.segmented_control(t("patch"), [1, 2, 3], default=1, help=t("patch_help"),
                                format_func=lambda g: t("off") if g == 1 else num(f"{g}×{g}")) or 1
    threshold = st.slider(t("threshold"), 0.40, 0.95, 0.60, 0.05, format="%.2f")

items = ([("camera", None, shot.getvalue())] if shot else []) + \
        [("upload", u.name, u.getvalue()) for u in (uploads or [])]

if not items:
    st.info(t("empty"), icon=":material/info:")

# ---------- results ----------
for source, name, data in items:
    key = hashlib.md5(data).hexdigest()[:12]
    try:
        with st.spinner(t("analysing")):
            arr, p, cam_img, patches, thumb = analyse(data, tuple(use), show_cam, grid, clf.cfg.get("trained", ""))
    except Exception as e:
        st.warning(f"{t('read_err')}: {name or ''} ({e})", icon=":material/error:")
        continue
    k = int(p.argmax())
    label, conf = clf.classes[k], float(p[k])
    if key not in log:
        log[key] = {"time": datetime.now().strftime("%H:%M:%S"), "source": source,
                    "image": name or f"camera_{datetime.now():%H%M%S}.jpg",
                    "prediction": label, "confidence": round(conf, 4), "actual": ""}

    with st.container(border=True):
        bars = "".join(
            f"<div class='bar-row'><span class='n'>{cname(c)}</span><span class='b'>"
            f"<span class='f' style='width:{v * 100:.1f}%;background:{rgb(c)}'></span></span>"
            f"<span class='p'>{pct(v)}</span></div>"
            for c, v in sorted(zip(clf.classes, p), key=lambda x: -x[1]))
        title = f"<div class='res-info' style='margin:0 0 6px'>{log[key]['image']}</div>" if len(items) > 1 else ""
        st.markdown(
            f"{title}<div class='res'><img src='data:image/jpeg;base64,{thumb}' alt=''>"
            f"<div class='res-main'><div class='res-row'><span class='sw' style='background:{rgb(label)}'></span>"
            f"<span class='res-label'>{cname(label)}</span><span class='res-pct'>{pct(conf)}</span></div>"
            f"<div class='res-info'>{CLASS_INFO[label][lang_idx()] if label in CLASS_INFO else ''}</div></div></div>"
            f"<div class='bars'>{bars}</div>", unsafe_allow_html=True)
        if conf < threshold:
            st.warning(t("low"), icon=":material/warning:")

        if cam_img is not None:
            with st.container(key=f"pair_{key}"):
                c1, c2 = st.columns(2)
                c1.image(arr, caption=t("photo"), width="stretch")
                c2.image(cam_img, caption=t("heatmap_cap"), width="stretch")
        else:
            with st.expander(t("view_photo"), icon=":material/image:"):
                st.image(arr, width="stretch")
        if patches is not None:
            st.image(patches[1], caption=t("patch"), width="stretch")
            st.markdown("<div class='legend'>" + "".join(
                f"<span><span class='sw' style='background:{rgb(c)}'></span>{cname(c)}</span>"
                for c in clf.classes) + "</div>", unsafe_allow_html=True)

        actual = st.segmented_control(t("actual"), clf.classes + ["Other"], format_func=cname, key=f"actual_{key}")
        log[key]["actual"] = actual or ""
        if actual:
            if actual == label:
                st.caption(f":material/check_circle: {t('correct')}")
            else:
                st.caption(f":material/cancel: {t('wrong', pred=cname(label))}")

# ---------- session test log ----------
if log:
    with st.expander(f"{t('log')} ({num(str(len(log)))})", icon=":material/fact_check:", expanded=len(log) > 1):
        df = pd.DataFrame(log.values())
        checked = df[df.actual != ""]
        if len(checked):
            acc = (checked.prediction == checked.actual).mean()
            st.markdown(t("acc", acc=num(f"{acc:.0%}"), n=num(str(len(checked))), t=num(str(len(df)))))
        view = df.copy()
        for col in ("prediction", "actual"):
            view[col] = view[col].map(lambda c: cname(c) if c else "")
        view["source"] = view["source"].map(lambda s: t("tab_cam") if s == "camera" else t("tab_up"))
        view["confidence"] = view["confidence"].map(pct)
        view["time"] = view["time"].map(num)
        st.dataframe(view.rename(columns=TEXT["cols"][lang_idx()]), hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        c1.download_button(t("download"), df.to_csv(index=False).encode(),  # CSV keeps English labels for analysis
                           f"soil_test_log_{datetime.now():%Y%m%d_%H%M}.csv", "text/csv",
                           icon=":material/download:", width="stretch")
        if c2.button(t("clear"), icon=":material/delete:", width="stretch"):
            st.session_state.log = {}
            st.rerun()

# ---------- about ----------
with st.expander(t("about"), icon=":material/info:"):
    for m in clf.cfg["models"]:
        if m["arch"] in clf.models:
            st.markdown(t("about_model", name=PRETTY.get(m["arch"], m["arch"]),
                          params=num(str(m["params_millions"])), mb=num(str(m.get("weights_mb", "?"))),
                          acc=num(f"{m['test_accuracy']:.1%}")))
    st.caption(t("about_note"))
