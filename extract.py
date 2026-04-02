import sys
try:
    import fitz
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "PyMuPDF"])
    import fitz

doc = fitz.open("DPL303.pdf")
text = "\n".join(page.get_text() for page in doc)
with open("pdf_content.txt", "w", encoding="utf-8") as f:
    f.write(text)
print("Extracted PDF to pdf_content.txt")
