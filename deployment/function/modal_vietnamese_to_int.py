import modal
from pathlib import Path


_local_converter = Path(__file__).with_name("vietnamese_to_int.py")

image = (
    modal.Image.debian_slim()
    .pip_install("fastapi[standard]")
    .add_local_file(str(_local_converter), "/root/vietnamese_to_int.py", copy=True)
    .workdir("/root")
)

app = modal.App(name="vietnamese-to-int")


@app.function(image=image)
@modal.fastapi_endpoint(method="POST")
def convert(payload: dict):
    from vietnamese_to_int import vietnamese_to_int

    text = payload.get("text", "")
    result = vietnamese_to_int(text)
    return {"result": result}
