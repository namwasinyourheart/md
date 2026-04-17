import modal
from pathlib import Path


_local_converter = Path(__file__).with_name("int_to_vietnamese.py")

image = (
    modal.Image.debian_slim()
    .pip_install("fastapi[standard]")
    .add_local_file(str(_local_converter), "/root/int_to_vietnamese.py", copy=True)
    .workdir("/root")
)

app = modal.App(name="int-to-vietnamese")


@app.function(image=image)
@modal.fastapi_endpoint(method="POST")
def convert(payload: dict):
    from int_to_vietnamese import number_to_vietnamese

    number = payload.get("number", 0)
    zero_read = payload.get("zero_read", "lẻ")
    four_read = payload.get("four_read", "auto")
    result = number_to_vietnamese(number, zero_read=zero_read, four_read=four_read)
    return {"result": result}
