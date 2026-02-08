import model_loader
import pipeline
from PIL import Image, ImageFilter
from transformers import CLIPTokenizer
import torch
import numpy as np
import time
import os


# ──────────────────────────────────────────────────────────────
# setup (runs once when the script is imported or executed)
# ──────────────────────────────────────────────────────────────

DEVICE = "cpu"
ALLOW_CUDA = False
ALLOW_MPS = True

if torch.backends.mps.is_available() and ALLOW_MPS:
    DEVICE = "mps"
elif torch.cuda.is_available() and ALLOW_CUDA:
    DEVICE = "cuda"

print(f"Using device: {DEVICE}")

TOKENIZER = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
MODEL_FILE = "../data/v1-5-pruned-emaonly.ckpt"
MODELS = model_loader.preload_models_from_standard_weights(MODEL_FILE, DEVICE)

OUTPUT_DIR = "../output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def save(image, label="output"):
    """save an image with a timestamp so each run creates a new file."""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    path = os.path.join(OUTPUT_DIR, f"{label}_{timestamp}.png")
    Image.fromarray(image).save(path)
    print(f"saved to {path}")
    return path


# ──────────────────────────────────────────────────────────────
# 1. text to image
# ──────────────────────────────────────────────────────────────
# the simplest mode: describe what you want, get an image.
#
# key variables:
#   prompt      - what you want to see
#   uncond_prompt (negative prompt) - what you want to avoid
#   cfg_scale   - how strongly the model follows the prompt.
#                 1 = ignore prompt (random image), 14 = follow it rigidly.
#                 sweet spot is usually 7-9.
#   n_inference_steps - more steps = higher quality but slower.
#                       50 is standard, 20 is fast/rough.
#   seed        - same seed + same prompt = same image. use None for random.
#
# how it works:
#   starts from pure random noise in latent space, then the UNet
#   iteratively denoises it, guided by the text embedding from CLIP.
#   the decoder converts the final latent into a 512x512 pixel image.

def text_to_image(
    prompt,
    uncond_prompt="",
    cfg_scale=8,
    n_inference_steps=50,
    seed=None,
):
    seed = seed or int(time.time())

    image = pipeline.generate(
        prompt=prompt,
        uncond_prompt=uncond_prompt,
        input_image=None,         # no input image = pure text-to-image
        strength=1.0,             # irrelevant when there's no input image
        do_cfg=True,
        cfg_scale=cfg_scale,
        sampler_name="ddpm",
        n_inference_steps=n_inference_steps,
        seed=seed,
        models=MODELS,
        device=DEVICE,
        idle_device="cpu",
        tokenizer=TOKENIZER,
    )

    save(image, "txt2img")
    return image


# ──────────────────────────────────────────────────────────────
# 2. image to image
# ──────────────────────────────────────────────────────────────
# takes an existing image and transforms it according to a prompt.
#
# key variable:
#   strength    - controls how much the output differs from the input.
#                 0.0 = output is basically the input (no change).
#                 1.0 = output is fully generated (input is ignored).
#                 0.3-0.5 = subtle edits (change style, keep structure).
#                 0.7-0.9 = major changes (keep rough composition only).
#
# how it works:
#   the input image is encoded into latent space by the VAE encoder,
#   then noise is added according to `strength`. high strength = more
#   noise = the model has more freedom to change things. the UNet then
#   denoises from that noisy starting point (instead of pure noise),
#   guided by the text prompt. this is why low strength preserves the
#   original image -- fewer denoising steps means less opportunity to
#   deviate.

def image_to_image(
    prompt,
    image_path,
    strength=0.6,
    uncond_prompt="",
    cfg_scale=8,
    n_inference_steps=50,
    seed=None,
):
    seed = seed or int(time.time())
    input_image = Image.open(image_path).convert("RGB")

    image = pipeline.generate(
        prompt=prompt,
        uncond_prompt=uncond_prompt,
        input_image=input_image,  # this is what makes it img2img
        strength=strength,        # THE key difference from txt2img
        do_cfg=True,
        cfg_scale=cfg_scale,
        sampler_name="ddpm",
        n_inference_steps=n_inference_steps,
        seed=seed,
        models=MODELS,
        device=DEVICE,
        idle_device="cpu",
        tokenizer=TOKENIZER,
    )

    save(image, "img2img")
    return image


# ──────────────────────────────────────────────────────────────
# 3. inpainting
# ──────────────────────────────────────────────────────────────
# replaces a masked region of an image with generated content.
#
# key variables:
#   mask_image_path - a black & white image where:
#                     white = area to regenerate (inpaint)
#                     black = area to keep unchanged
#   strength        - higher = more creative fills, lower = blends more
#                     with the original. 0.7-0.9 works well for inpainting.
#
# how it works:
#   this is a simplified inpainting approach using img2img under the hood.
#   the masked region is blurred/filled so the model has something to work
#   with, then img2img regenerates the image. after generation, we composite
#   the original pixels back into the unmasked areas. this isn't as good as
#   a dedicated inpainting model (which conditions on the mask during
#   denoising), but it works reasonably well for simple edits.

def inpaint(
    prompt,
    image_path,
    mask_image_path,
    strength=0.8,
    uncond_prompt="",
    cfg_scale=8,
    n_inference_steps=50,
    seed=None,
):
    seed = seed or int(time.time())

    original = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_image_path).convert("L").resize(original.size)

    # prepare the input: blur the masked region so the model has a smooth
    # starting point instead of sharp edges from the original content
    blurred = original.filter(ImageFilter.GaussianBlur(radius=20))
    masked_input = Image.composite(blurred, original, mask)

    image = pipeline.generate(
        prompt=prompt,
        uncond_prompt=uncond_prompt,
        input_image=masked_input,
        strength=strength,
        do_cfg=True,
        cfg_scale=cfg_scale,
        sampler_name="ddpm",
        n_inference_steps=n_inference_steps,
        seed=seed,
        models=MODELS,
        device=DEVICE,
        idle_device="cpu",
        tokenizer=TOKENIZER,
    )

    # composite: paste the original pixels back into unmasked areas
    generated = Image.fromarray(image)
    mask_blurred = mask.filter(ImageFilter.GaussianBlur(radius=5))
    result = Image.composite(generated, original, mask_blurred)
    result_array = np.array(result)

    save(result_array, "inpaint")
    return result_array


# ──────────────────────────────────────────────────────────────
# 4. style transfer
# ──────────────────────────────────────────────────────────────
# re-renders an image in a different style while keeping its structure.
#
# the trick is using a LOW strength (0.3-0.5) so the original image's
# composition is preserved, but the style described in the prompt is
# applied. this is just img2img with specific parameter choices.
#
# key insight: strength is the single most important parameter here.
#   too low (0.1-0.2) = barely any style change
#   sweet spot (0.3-0.5) = keeps structure, changes style
#   too high (0.7+) = loses the original composition entirely

def style_transfer(
    prompt,
    image_path,
    strength=0.4,
    uncond_prompt="",
    cfg_scale=10,
    n_inference_steps=50,
    seed=None,
):
    seed = seed or int(time.time())
    input_image = Image.open(image_path).convert("RGB")

    image = pipeline.generate(
        prompt=prompt,
        uncond_prompt=uncond_prompt,
        input_image=input_image,
        strength=strength,        # low strength = keep structure, change style
        do_cfg=True,
        cfg_scale=cfg_scale,      # higher cfg to push the style harder
        sampler_name="ddpm",
        n_inference_steps=n_inference_steps,
        seed=seed,
        models=MODELS,
        device=DEVICE,
        idle_device="cpu",
        tokenizer=TOKENIZER,
    )

    save(image, "style")
    return image


# ──────────────────────────────────────────────────────────────
# 5. image variations
# ──────────────────────────────────────────────────────────────
# generates variations of an existing image using a generic prompt.
#
# uses img2img with a vague prompt so the model is free to improvise.
# each different seed produces a different variation. strength controls
# how far each variation strays from the original.

def image_variations(
    image_path,
    num_variations=3,
    strength=0.5,
    n_inference_steps=50,
):
    input_image = Image.open(image_path).convert("RGB")
    # a vague prompt gives the model freedom to create variations
    prompt = "highly detailed, high quality, sharp"

    images = []
    for i in range(num_variations):
        seed = int(time.time()) + i

        image = pipeline.generate(
            prompt=prompt,
            uncond_prompt="",
            input_image=input_image,
            strength=strength,
            do_cfg=True,
            cfg_scale=5,          # lower cfg = less constrained = more variety
            sampler_name="ddpm",
            n_inference_steps=n_inference_steps,
            seed=seed,
            models=MODELS,
            device=DEVICE,
            idle_device="cpu",
            tokenizer=TOKENIZER,
        )

        save(image, f"variation_{i}")
        images.append(image)

    return images


# ──────────────────────────────────────────────────────────────
# run whichever function you want below
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # --- text to image ---
    text_to_image(
        prompt="A dog with sunglasses, wearing comfy hat, looking at camera, highly detailed, ultra sharp, cinematic, 100mm lens, 8k resolution.",
        cfg_scale=14,
        n_inference_steps=50,
    )

    # --- image to image ---
    # image_to_image(
    #     prompt="a watercolor painting of a landscape",
    #     image_path="../images/input.jpg",
    #     strength=0.6,
    # )

    # --- inpainting ---
    # inpaint(
    #     prompt="a red sports car",
    #     image_path="../images/input.jpg",
    #     mask_image_path="../images/mask.png",  # white = area to replace
    #     strength=0.8,
    # )

    # --- style transfer ---
    # style_transfer(
    #     prompt="in the style of a studio ghibli anime, vibrant colors",
    #     image_path="../images/input.jpg",
    #     strength=0.4,
    # )

    # --- image variations ---
    # image_variations(
    #     image_path="../images/input.jpg",
    #     num_variations=3,
    #     strength=0.5,
    # )
