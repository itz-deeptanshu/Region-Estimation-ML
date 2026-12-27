import hashlib
from datetime import datetime, timezone
from pathlib import Path
from fpdf import FPDF
from PIL import Image, ImageOps
from config import OUT_DIR, MODEL

def safe(text):
    return str(text).encode("latin-1", "replace").decode("latin-1")

def build_pdf(filename, data, result, gps_text, heat_img, cal):
    pdf = FPDF()
    pdf.add_page()

    def line(text, size=9, style="", h=4.5):
        pdf.set_font("Helvetica", style, size)
        pdf.multi_cell(0, h, safe(text), new_x="LMARGIN", new_y="NEXT")

    version = hashlib.sha256(Path(OUT_DIR, "mlp.pt").read_bytes()).hexdigest()[:12]
    line("Image Region Estimation Report", 15, "B", 9)
    line(f"Created: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC")
    line(f"File: {filename}")
    line(f"SHA-256: {hashlib.sha256(data).hexdigest()}")
    line(f"Model: {MODEL} + MLP {version}")
    line(f"Temperature: {cal['temperature']:.2f}, threshold: {cal['threshold']:.2f}")

    line("Result", 12, "B", 8)
    line("INCONCLUSIVE" if result["inconclusive"] else "Above confidence threshold",
         10, "B")
    for name, c in result["ranked"]:
        line(f"{name}: {c:.1%}")
    line("Crops agree" if result["stable"] else "Crops disagree")
    line(f"GPS check: {gps_text}")
    line("Evidence: model's view, heatmap and similar photos", 12, "B", 8)
    y = pdf.get_y()
    view = Image.fromarray((result["view"] * 255).astype("uint8"))
    pdf.image(view, x=10, y=y, w=65)
    pdf.image(heat_img, x=80, y=y, w=65)

    y += 68
    for i, m in enumerate(result["similar"]):
        thumb = ImageOps.fit(Image.open(m["path"]).convert("RGB"), (300, 300))
        pdf.image(thumb, x=10 + i * 38, y=y, w=36)
        pdf.set_xy(10 + i * 38, y + 37)
        pdf.set_font("Helvetica", size=7)
        pdf.cell(36, 4, safe(f"{m['country']} ({m['score']:.2f})"))
    pdf.set_xy(10, y + 43)

    credits = sorted({str(m["credit"]) for m in result["similar"]})
    line(f"Photos: Mapillary contributors {', '.join(credits)} (CC BY-SA)", 7, h=3.5)

    line("Limitations", 12, "B", 8)
    line("Investigative aid only. It does not prove where a photo was taken. "
         "It covers 103 countries and can be confidently wrong, especially on "
         "indoor, blurred or unfamiliar images. GPS data can be removed or faked. "
         "Similar photos and the heatmap are supporting clues, not proof.")
    return bytes(pdf.output())