import os
import uuid
import subprocess
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse

app = FastAPI()

UPLOAD_DIR = "/tmp"
OUTPUT_DIR = "/tmp"

@app.post("/convert")
async def convert_docx_to_pdf(file: UploadFile = File(...)):
    # Generate unique filenames
    file_id = str(uuid.uuid4())
    input_path = os.path.join(UPLOAD_DIR, f"{file_id}.docx")
    output_path = os.path.join(OUTPUT_DIR, f"{file_id}.pdf")

    # Save uploaded file
    with open(input_path, "wb") as f:
        f.write(await file.read())

    # Convert using LibreOffice
    try:
        subprocess.run([
            "libreoffice",
            "--headless",
            "--convert-to", "pdf",
            "--outdir", OUTPUT_DIR,
            input_path
        ], check=True)
    except subprocess.CalledProcessError:
        return {"error": "Conversion failed"}

    # LibreOffice output naming
    generated_pdf = input_path.replace(".docx", ".pdf")

    return FileResponse(
        generated_pdf,
        media_type="application/pdf",
        filename="output.pdf"
    )