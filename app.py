import io
import matplotlib
import numpy as np
import streamlit as st
from PIL import Image
from evidence import Evidence
from exif_check import GpsCheck
from predict import Predictor
from report import build_pdf

st.set_page_config(page_title="Image Region Estimation", layout="wide")

@st.cache_resource
def load():
    return Evidence(Predictor()), GpsCheck()

@st.cache_data(show_spinner="Analysing...", max_entries=20)
def analyse(data):
    evidence, gps_check = load()
    image = Image.open(io.BytesIO(data))
    result = evidence(image)
    return result, gps_check(image, result)

def overlay(view, heat):
    up = np.kron(heat, np.ones((32, 32)))
    limit = np.abs(up).max() or 1
    colour = matplotlib.colormaps["RdBu_r"](up / limit / 2 + 0.5)[..., :3]
    return Image.fromarray(((view + colour) * 127.5).astype(np.uint8))

st.title("Image Region Estimation for Digital Forensics")
st.caption("Suggests leads. It does not prove where a photo was taken.")
upload = st.file_uploader("Upload an outdoor photo", type=["jpg", "jpeg", "png"])

if upload:
    data = upload.getvalue()
    result, gps_text = analyse(data)
    heat_img = overlay(result["view"], result["heat"])

    if result["inconclusive"]:
        st.warning("Inconclusive: treat the ranking as weak leads only.")
    else:
        st.success(f"Likely region: {result['ranked'][0][0]}")
    for name, c in result["ranked"]:
        st.progress(c, text=f"{name}: {c:.1%}")
    if not result["stable"]:
        st.write("Different crops of this photo gave different answers.")
    st.write(f"**GPS check:** {gps_text}")

    left, right = st.columns(2)
    left.image(result["view"], caption="What the model saw")
    right.image(heat_img, caption="Red supports the top country, blue opposes it")

    st.subheader("Similar photos")
    for col, m in zip(st.columns(5), result["similar"]):
        col.image(str(m["path"]), caption=f"{m['country']} ({m['score']:.2f})")

    pdf = build_pdf(upload.name, data, result, gps_text, heat_img,
                    load()[0].p.cal)
    st.download_button("Download PDF report", pdf, "region_report.pdf",
                       "application/pdf")

    col.image(str(m["path"]),
                caption=f"{m['country']} ({m['score']:.2f}) © {m['credit']}")