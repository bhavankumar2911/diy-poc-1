import os
import numpy as np
import torch
import cv2
from PIL import Image
from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline

VESSEL_TYPES   = ["ewer"]
DESIGN_PATCHES = ["6", "7"]
N_INSTANCES    = 3
IMAGE_SIZE     = 1024

INPUT_DIR  = "inputs"
OUTPUT_DIR = "outputs"

GUIDANCE_SCALE       = 7.5
NUM_INFERENCE_STEPS  = 30
CONTROLNET_SCALE     = 0.7
IP_ADAPTER_SCALE     = 0.6
CANNY_LOW_THRESHOLD  = 100
CANNY_HIGH_THRESHOLD = 200

if torch.cuda.is_available():
    DEVICE = "cuda"
    DTYPE  = torch.float16
else:
    DEVICE = "cpu"
    DTYPE  = torch.float32

print(f"Using device: {DEVICE}")


def load_vessel_reference_images(vessel_name: str) -> list[Image.Image]:
    vessel_folder = os.path.join(INPUT_DIR, "vessels", vessel_name)
    supported_extensions = (".jpg", ".jpeg", ".png", ".webp")
    reference_images = []
    for filename in sorted(os.listdir(vessel_folder)):
        if filename.lower().endswith(supported_extensions):
            loaded_image = Image.open(os.path.join(vessel_folder, filename)).convert("RGB")
            reference_images.append(loaded_image.resize((IMAGE_SIZE, IMAGE_SIZE)))
    if not reference_images:
        raise FileNotFoundError(f"No images found in {vessel_folder}")
    print(f"  Loaded {len(reference_images)} reference images for '{vessel_name}'")
    return reference_images


def compute_averaged_canny_edge_map(reference_images: list[Image.Image]) -> Image.Image:
    individual_edge_maps = []
    for reference_image in reference_images:
        grayscale_array = np.array(reference_image.convert("L"))
        edge_map = cv2.Canny(grayscale_array, CANNY_LOW_THRESHOLD, CANNY_HIGH_THRESHOLD)
        individual_edge_maps.append(edge_map.astype(np.float32))
    averaged_edge_map = np.mean(individual_edge_maps, axis=0)
    if averaged_edge_map.max() > 0:
        averaged_edge_map = (averaged_edge_map / averaged_edge_map.max() * 255).astype(np.uint8)
    else:
        averaged_edge_map = averaged_edge_map.astype(np.uint8)
    rgb_edge_map = cv2.cvtColor(averaged_edge_map, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(rgb_edge_map)


def compute_averaged_clip_embedding(reference_images: list[Image.Image], ip_adapter_model):
    per_image_embeddings = []
    for reference_image in reference_images:
        with torch.no_grad():
            image_embedding = ip_adapter_model.get_image_embeds(reference_image)
        per_image_embeddings.append(image_embedding)
    stacked_embeddings = torch.cat(per_image_embeddings, dim=0)
    averaged_embedding = stacked_embeddings.mean(dim=0, keepdim=True)
    return averaged_embedding


def build_positive_and_negative_prompts(vessel_name: str) -> tuple[str, str]:
    positive_prompt = (
        f"product photograph of a ceramic {vessel_name}, "
        f"pure white seamless background, "
        f"professional studio lighting, soft diffused light, no shadows, "
        f"photorealistic, sharp focus, high resolution, "
        f"centered, full vessel visible, clean minimal composition, "
        f"DSLR camera, 85mm lens"
    )
    negative_prompt = (
        "painting, illustration, drawing, render, CGI, cartoon, sketch, "
        "artwork, watercolor, oil painting, artistic, stylized, "
        "blurry, deformed, low quality, ugly, cropped, "
        "dark background, colored background, gradient background, "
        "shadow, hard shadow, drop shadow, reflection, "
        "multiple objects, extra vessel, text, watermark, logo"
    )
    return positive_prompt, negative_prompt


def load_sdxl_controlnet_ip_adapter_pipeline() -> StableDiffusionXLControlNetPipeline:
    print("\nLoading ControlNet (Canny SDXL)...")
    canny_controlnet_model = ControlNetModel.from_pretrained(
        "diffusers/controlnet-canny-sdxl-1.0",
        torch_dtype=DTYPE
    )
    print("Loading SDXL base pipeline...")
    generation_pipeline = StableDiffusionXLControlNetPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        controlnet=canny_controlnet_model,
        torch_dtype=DTYPE,
        use_safetensors=True
    ).to(DEVICE)
    if DEVICE == "cuda":
        generation_pipeline.enable_model_cpu_offload()
    print("Loading IP-Adapter (SDXL)...")
    generation_pipeline.load_ip_adapter(
        "h94/IP-Adapter",
        subfolder="sdxl_models",
        weight_name="ip-adapter_sdxl.bin"
    )
    generation_pipeline.set_ip_adapter_scale(IP_ADAPTER_SCALE)
    print("All models loaded.\n")
    return generation_pipeline


def generate_vessel_patch_combination(
    generation_pipeline: StableDiffusionXLControlNetPipeline,
    vessel_name: str,
    patch_name: str,
    averaged_edge_map: Image.Image,
    vessel_reference_images: list[Image.Image],
    patch_image: Image.Image,
    number_of_instances: int
):
    combination_output_dir = os.path.join(OUTPUT_DIR, vessel_name, patch_name)
    os.makedirs(combination_output_dir, exist_ok=True)

    positive_prompt, negative_prompt = build_positive_and_negative_prompts(vessel_name)
    ip_adapter_input_images = patch_image

    for instance_index in range(number_of_instances):
        deterministic_seed = (
            VESSEL_TYPES.index(vessel_name) * 10000
            + DESIGN_PATCHES.index(patch_name) * 100
            + instance_index
        )
        deterministic_generator = torch.Generator(device=DEVICE).manual_seed(deterministic_seed)

        generated_image = generation_pipeline(
            prompt=positive_prompt,
            negative_prompt=negative_prompt,
            image=averaged_edge_map,
            ip_adapter_image=ip_adapter_input_images,
            controlnet_conditioning_scale=CONTROLNET_SCALE,
            guidance_scale=GUIDANCE_SCALE,
            num_inference_steps=NUM_INFERENCE_STEPS,
            generator=deterministic_generator,
            height=IMAGE_SIZE,
            width=IMAGE_SIZE,
        ).images[0]

        output_filename = f"{vessel_name}_{patch_name}_{instance_index:03d}.png"
        generated_image.save(os.path.join(combination_output_dir, output_filename))
        print(f"  ✓  {vessel_name} × {patch_name} × {instance_index:03d}  →  {output_filename}")

    print(f"  Done: {number_of_instances} images saved to {combination_output_dir}\n")


def save_edge_map_for_inspection(vessel_name: str, averaged_edge_map: Image.Image):
    edge_map_output_dir = os.path.join(OUTPUT_DIR, "_edge_maps")
    os.makedirs(edge_map_output_dir, exist_ok=True)
    averaged_edge_map.save(os.path.join(edge_map_output_dir, f"{vessel_name}_edge_map.png"))
    print(f"  Edge map saved to {edge_map_output_dir}/{vessel_name}_edge_map.png")


def main():
    generation_pipeline = load_sdxl_controlnet_ip_adapter_pipeline()

    print("=== Pre-processing vessel reference images ===")
    preprocessed_vessel_data = {}
    for vessel_name in VESSEL_TYPES:
        print(f"\nProcessing '{vessel_name}'...")
        try:
            reference_images  = load_vessel_reference_images(vessel_name)
            averaged_edge_map = compute_averaged_canny_edge_map(reference_images)
            save_edge_map_for_inspection(vessel_name, averaged_edge_map)
            preprocessed_vessel_data[vessel_name] = {
                "reference_images":  reference_images,
                "averaged_edge_map": averaged_edge_map,
            }
        except FileNotFoundError as missing_folder_error:
            print(f"  SKIPPING: {missing_folder_error}")

    print("\n=== Loading design patches ===")
    loaded_patch_images = {}
    for patch_name in DESIGN_PATCHES:
        patch_file_path = os.path.join(INPUT_DIR, "patches", f"{patch_name}.png")
        if os.path.exists(patch_file_path):
            loaded_patch_images[patch_name] = (
                Image.open(patch_file_path).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
            )
            print(f"  Loaded patch: {patch_name}")
        else:
            print(f"  SKIPPING patch '{patch_name}': not found at {patch_file_path}")

    total_images_to_generate = len(preprocessed_vessel_data) * len(loaded_patch_images) * N_INSTANCES
    print(f"\n=== Starting generation: {total_images_to_generate} total images ===\n")

    for vessel_name, vessel_data in preprocessed_vessel_data.items():
        for patch_name, patch_image in loaded_patch_images.items():
            print(f"--- {vessel_name} × {patch_name} ---")
            generate_vessel_patch_combination(
                generation_pipeline=generation_pipeline,
                vessel_name=vessel_name,
                patch_name=patch_name,
                averaged_edge_map=vessel_data["averaged_edge_map"],
                vessel_reference_images=vessel_data["reference_images"],
                patch_image=patch_image,
                number_of_instances=N_INSTANCES,
            )

    print("=== Pipeline complete ===")
    print(f"All outputs saved to: {os.path.abspath(OUTPUT_DIR)}/")


if __name__ == "__main__":
    main()