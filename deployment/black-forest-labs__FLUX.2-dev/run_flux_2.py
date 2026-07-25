import argparse
import base64
import json
import sys
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

import requests
from PIL import Image


def image_to_base64(image_source: str) -> str:
    if urlparse(image_source).scheme in ("http", "https"):
        resp = requests.get(image_source)
        resp.raise_for_status()
        return base64.b64encode(resp.content).decode()
    else:
        path = Path(image_source)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {image_source}")
        return base64.b64encode(path.read_bytes()).decode()


def main():
    parser = argparse.ArgumentParser(description="Run FLUX.2-dev inference")
    parser.add_argument("--api-url", default="https://duyle900227--black-forest-labs--flux-2-dev-serve.modal.run/run/black-forest-labs/FLUX.2-dev")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--image", help="Path or URL to input image")
    parser.add_argument("--output", default="output.jpg")
    parser.add_argument("--width", type=int, default=1024, choices=[256, 512, 768, 1024])
    parser.add_argument("--height", type=int, default=1024, choices=[256, 512, 768, 1024])
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-random-seed", action="store_true", help="Use fixed seed instead of random")
    parser.add_argument("--prompt-upsampling", action="store_true", help="Enable VLM prompt enhancement")
    parser.add_argument("--match-input-size", action="store_true", help="Match output size to input image size")
    parser.add_argument("--show-body", action="store_true", help="Print request body before sending")
    args = parser.parse_args()

    body = {
        "input": {
            "prompt": args.prompt,
            "advanced_settings": {
                "prompt_upsampling": {"enabled": args.prompt_upsampling},
                "seed_configuration": {
                    "seed": args.seed,
                    "randomize_seed": not args.no_random_seed,
                },
                "dimensions": {
                    "width": args.width,
                    "height": args.height,
                },
                "match_input_size": args.match_input_size,
                "inference_parameters": {
                    "num_inference_steps": args.steps,
                    "guidance_scale": args.guidance,
                },
            },
        }
    }

    if args.image:
        body["input"]["image_base64"] = image_to_base64(args.image)

    if args.show_body:
        print(json.dumps(body, indent=2))

    print(f"Calling {args.api_url} ...")
    resp = requests.post(args.api_url, json=body)

    if resp.status_code == 200:
        try:
            img = Image.open(BytesIO(resp.content))
            img.verify()
            img = Image.open(BytesIO(resp.content))
            Path(args.output).write_bytes(resp.content)
            print(f"Saved {args.output} ({img.size[0]}x{img.size[1]})")
        except Exception:
            print(f"Response is not a valid image (content-type: {resp.headers.get('content-type')})")
            print(resp.text[:500])
            sys.exit(1)
    else:
        print(f"Error {resp.status_code}: {resp.text[:500]}")
        sys.exit(1)


if __name__ == "__main__":
    main()
