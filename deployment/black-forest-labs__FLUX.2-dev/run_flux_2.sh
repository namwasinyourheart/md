python run_flux_2.py \
  --api-url https://lourenaud091001--diffusers--flux-2-dev-bnb-4bit-serve.modal.run/run/diffusers/FLUX.2-dev-bnb-4bit \
  --prompt "Image enhancement only.

Faithfully restore this image while preserving the original content exactly as it is. Maintain the original resolution, composition, framing, perspective, camera angle, focal length, colors, white balance, lighting, shadows, textures, materials, facial identity, clothing, background, and every object in the scene.

Improve only the technical image quality by reducing noise, removing compression artifacts, recovering lost fine details, restoring natural textures, refining edges, improving local contrast, and increasing clarity while keeping the result completely natural and realistic.

Do not add, remove, replace, or modify any objects, people, facial features, expressions, pose, hairstyle, clothing, background, lighting direction, colors, geometry, or artistic style. Do not beautify or stylize the image. No hallucinated details. No HDR look. No oversharpening. No oversmoothing. No AI-generated appearance.

The output should look like the original photograph, only cleaner and of higher quality, with identical visual content." \
  --match-input-size


# https://wuhwhencisjndd--black-forest-labs--flux-2-dev-serve.modal.run