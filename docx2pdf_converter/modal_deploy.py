import importlib
import sys
from pathlib import Path

import modal

app = modal.App("docx2pdf-converter")

image = (
    modal.Image.from_dockerfile("Dockerfile")
    .add_local_dir(
        local_path=Path(__file__).parent,
        remote_path="/app",
    )
)


@app.function(
    image=image,
    timeout=60 * 10,
)
@modal.asgi_app()
def fastapi_app():
    sys.path.insert(0, "/app")
    mod = importlib.import_module("app")
    return mod.app
