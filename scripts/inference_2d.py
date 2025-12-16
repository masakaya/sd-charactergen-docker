#!/usr/bin/env python3
"""
CharacterGen 2D Stage Inference Script
Generate multi-view images from a single anime character image.
"""

import argparse
import io
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import PIL
import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image
from einops import rearrange

# Add CharacterGen to path
sys.path.insert(0, '/app/CharacterGen/2D_Stage')

from omegaconf import OmegaConf
from transformers import CLIPTextModel, CLIPTokenizer, CLIPImageProcessor, CLIPVisionModelWithProjection
from diffusers import AutoencoderKL, DDIMScheduler
from tuneavideo.models.unet_mv2d_condition import UNetMV2DConditionModel
from tuneavideo.models.unet_mv2d_ref import UNetMV2DRefModel
from tuneavideo.models.PoseGuider import PoseGuider
from tuneavideo.pipelines.pipeline_tuneavideo import TuneAVideoPipeline
from huggingface_hub import hf_hub_download, list_repo_files


# View names for output
VIEW_NAMES = ['front', 'left', 'back', 'right']


def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def check_dtype_support():
    """Check GPU and return appropriate dtype for memory efficiency."""
    if not torch.cuda.is_available():
        return torch.float32

    # Always use float16 for better memory efficiency
    # float16 uses less VRAM than bfloat16 and is more widely supported
    total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU total memory: {total_memory:.2f} GiB")

    if total_memory < 8:
        print("Low VRAM detected (<8GB), using float16 with aggressive memory optimization")
    else:
        print("Using float16 for memory efficiency")

    return torch.float16


def download_models():
    """Download CharacterGen models from HuggingFace."""
    repo_id = "zjpshadow/CharacterGen"
    all_files = list_repo_files(repo_id, revision="main")

    base_dir = "/app/CharacterGen"

    for file in all_files:
        local_path = os.path.join(base_dir, file)
        if os.path.exists(local_path):
            continue
        if file.startswith("2D_Stage"):
            print(f"Downloading: {file}")
            hf_hub_download(repo_id, file, local_dir=base_dir)


def get_bg_color(bg_color):
    """Get background color array."""
    if bg_color == 'white':
        bg_color = np.array([1., 1., 1.], dtype=np.float32)
    elif bg_color == 'black':
        bg_color = np.array([0., 0., 0.], dtype=np.float32)
    elif bg_color == 'gray':
        bg_color = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    elif bg_color == 'random':
        bg_color = np.random.rand(3)
    elif isinstance(bg_color, float):
        bg_color = np.array([bg_color] * 3, dtype=np.float32)
    else:
        raise NotImplementedError
    return bg_color


def process_image(image, totensor):
    """Process input image for inference."""
    if not image.mode == "RGBA":
        image = image.convert("RGBA")

    # Find non-transparent pixels
    non_transparent = np.nonzero(np.array(image)[..., 3])
    if len(non_transparent[0]) == 0 or len(non_transparent[1]) == 0:
        # If fully transparent, use whole image
        min_x, max_x = 0, image.width - 1
        min_y, max_y = 0, image.height - 1
    else:
        min_x, max_x = non_transparent[1].min(), non_transparent[1].max()
        min_y, max_y = non_transparent[0].min(), non_transparent[0].max()
    image = image.crop((min_x, min_y, max_x, max_y))

    # paste to center
    max_dim = max(image.width, image.height)
    max_height = max_dim
    max_width = int(max_dim / 3 * 2)
    new_image = Image.new("RGBA", (max_width, max_height))
    left = (max_width - image.width) // 2
    top = (max_height - image.height) // 2
    new_image.paste(image, (left, top))

    image = new_image.resize((512, 768), resample=PIL.Image.BICUBIC)
    image = np.array(image)
    image = image.astype(np.float32) / 255.
    assert image.shape[-1] == 4  # RGBA
    alpha = image[..., 3:4]
    bg_color = get_bg_color("gray")
    image = image[..., :3] * alpha + bg_color * (1 - alpha)
    return totensor(image)


def load_pipeline(device: str = 'cuda'):
    """Load the CharacterGen 2D pipeline."""

    # Model configuration
    config_path = '/app/CharacterGen/2D_Stage/configs/infer.yaml'
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")

    config = OmegaConf.load(config_path)

    # Download models if needed
    print("Checking/downloading models...")
    download_models()

    # Get dtype
    weight_dtype = check_dtype_support()

    # Paths from config
    # Note: Original stabilityai/stable-diffusion-2-1 was removed from HuggingFace
    # Using community fork instead
    pretrained_model_path = "sd2-community/stable-diffusion-2-1"
    image_encoder_path = os.path.join('/app/CharacterGen/2D_Stage', config.image_encoder_path.lstrip('./'))
    ckpt_dir = os.path.join('/app/CharacterGen/2D_Stage', config.ckpt_dir.lstrip('./'))

    print(f"Loading from pretrained: {pretrained_model_path}")
    print(f"Image encoder path: {image_encoder_path}")
    print(f"Checkpoint dir: {ckpt_dir}")

    # Load components
    tokenizer = CLIPTokenizer.from_pretrained(pretrained_model_path, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(pretrained_model_path, subfolder="text_encoder")
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(image_encoder_path)
    feature_extractor = CLIPImageProcessor()
    vae = AutoencoderKL.from_pretrained(pretrained_model_path, subfolder="vae")

    # UNet config from config file
    unet_kwargs = OmegaConf.to_container(config.unet_from_pretrained_kwargs)
    local_crossattn = config.get('local_crossattn', True)

    unet = UNetMV2DConditionModel.from_pretrained_2d(
        pretrained_model_path,
        subfolder="unet",
        local_crossattn=local_crossattn,
        **unet_kwargs
    )
    ref_unet = UNetMV2DRefModel.from_pretrained_2d(
        pretrained_model_path,
        subfolder="unet",
        local_crossattn=local_crossattn,
        **unet_kwargs
    )

    # Pose guider if enabled
    use_pose_guider = config.get('use_pose_guider', True)
    if use_pose_guider:
        pose_guider = PoseGuider(noise_latent_channels=4).to(device)
    else:
        pose_guider = None

    # Load trained weights
    print("Loading checkpoint weights...")
    unet_params = torch.load(os.path.join(ckpt_dir, "pytorch_model.bin"), map_location="cpu")
    if use_pose_guider:
        pose_guider_params = torch.load(os.path.join(ckpt_dir, "pytorch_model_1.bin"), map_location="cpu")
        ref_unet_params = torch.load(os.path.join(ckpt_dir, "pytorch_model_2.bin"), map_location="cpu")
        pose_guider.load_state_dict(pose_guider_params)
    else:
        ref_unet_params = torch.load(os.path.join(ckpt_dir, "pytorch_model_1.bin"), map_location="cpu")

    unet.load_state_dict(unet_params)
    ref_unet.load_state_dict(ref_unet_params)

    # Move to device
    text_encoder.to(device, dtype=weight_dtype)
    image_encoder.to(device, dtype=weight_dtype)
    vae.to(device, dtype=weight_dtype)
    ref_unet.to(device, dtype=weight_dtype)
    unet.to(device, dtype=weight_dtype)

    # Disable gradients
    vae.requires_grad_(False)
    unet.requires_grad_(False)
    ref_unet.requires_grad_(False)

    # Memory optimizations
    total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    low_vram = total_memory < 8

    # NOTE: Do NOT enable attention slicing - CharacterGen's custom attention modules
    # use 'num_views' parameter which is incompatible with diffusers' SlicedAttnProcessor

    # Enable VAE tiling for large images
    if hasattr(vae, 'enable_tiling'):
        vae.enable_tiling()
        print("Enabled VAE tiling")

    # Clear cache before returning
    torch.cuda.empty_cache()
    print(f"Memory optimization complete. Low VRAM mode: {low_vram}")

    return {
        'tokenizer': tokenizer,
        'text_encoder': text_encoder,
        'image_encoder': image_encoder,
        'feature_extractor': feature_extractor,
        'vae': vae,
        'unet': unet,
        'ref_unet': ref_unet,
        'pose_guider': pose_guider,
        'config': config,
        'weight_dtype': weight_dtype,
        'pretrained_model_path': pretrained_model_path,
    }


def generate_views(
    components: dict,
    image: Image.Image,
    seed: int = 42,
    num_inference_steps: int = 40,
    device: str = 'cuda'
) -> list:
    """Generate multi-view images."""

    set_seed(seed)

    config = components['config']
    weight_dtype = components['weight_dtype']
    pretrained_model_path = components['pretrained_model_path']

    validation = OmegaConf.to_container(config.validation)
    use_noise = config.get('use_noise', False)
    use_shifted_noise = config.get('use_shifted_noise', False)
    unet_condition_type = config.get('unet_condition_type', 'image')

    # Check if low VRAM mode
    total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    low_vram = total_memory < 8

    # Setup scheduler
    noise_scheduler = DDIMScheduler.from_pretrained(pretrained_model_path, subfolder="scheduler")

    # Clear cache before creating pipeline
    torch.cuda.empty_cache()

    # For low VRAM, setup automatic CPU-GPU offloading for encoders
    if low_vram:
        print("Low VRAM: Setting up automatic CPU-GPU offloading...")

        def create_offload_hooks(model, name, target_device='cuda', offload_device='cpu'):
            """Create hooks to move model to GPU before forward, back to CPU after."""
            dtype = weight_dtype

            def pre_hook(module, input):
                module.to(target_device)
                torch.cuda.empty_cache()

            def post_hook(module, input, output):
                module.to(offload_device)
                torch.cuda.empty_cache()

            model.register_forward_pre_hook(pre_hook)
            model.register_forward_hook(post_hook)
            model.to(offload_device)
            print(f"  {name}: offload hooks registered")

        # Setup offload for text_encoder only
        # NOTE: image_encoder cannot be offloaded because clip_image_mean/std
        # buffers in _encode_image cause device mismatch errors
        create_offload_hooks(components['text_encoder'], 'text_encoder')

        torch.cuda.empty_cache()
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        free_mem = torch.cuda.memory_reserved(0) - torch.cuda.memory_allocated(0)
        print(f"Encoders offloaded. Free VRAM: {free_mem / (1024**2):.0f} MiB")

    # Create pipeline
    pipeline = TuneAVideoPipeline(
        vae=components['vae'],
        text_encoder=components['text_encoder'],
        tokenizer=components['tokenizer'],
        unet=components['unet'],
        ref_unet=components['ref_unet'],
        feature_extractor=components['feature_extractor'],
        image_encoder=components['image_encoder'],
        scheduler=noise_scheduler
    )

    # Memory optimizations
    pipeline.enable_vae_slicing()
    # NOTE: Do NOT enable attention slicing - CharacterGen's custom attention modules
    # use 'num_views' parameter which is incompatible with diffusers' SlicedAttnProcessor
    if hasattr(pipeline, 'enable_vae_tiling'):
        pipeline.enable_vae_tiling()
        print("Enabled pipeline VAE tiling")

    pipeline.set_progress_bar_config(disable=False)

    totensor = transforms.ToTensor()

    # Load pose data
    pose_json_path = '/app/CharacterGen/2D_Stage/material/pose.json'
    metas = json.load(open(pose_json_path, "r"))
    cameras = []
    pose_images = []
    input_path = '/app/CharacterGen/2D_Stage/material'

    val_height = 768
    val_width = 512

    for lm in metas:
        cameras.append(torch.tensor(np.array(lm[0]).reshape(4, 4).transpose(1, 0)[:3, :4]).reshape(-1))
        # Use crop mode like webui
        pose_image = Image.open(os.path.join(input_path, lm[1]))
        crop_area = (128, 0, 640, 768)
        pose_images.append(totensor(np.array(pose_image.crop(crop_area)).astype(np.float32)) / 255.)

    camera_matrixs = torch.stack(cameras).unsqueeze(0).to(device)
    pose_imgs_in = torch.stack(pose_images).to(device)

    # Prompt
    prompts = "high quality, best quality"
    prompt_ids = components['tokenizer'](
        prompts, max_length=components['tokenizer'].model_max_length,
        padding="max_length", truncation=True, return_tensors="pt"
    ).input_ids[0]

    # Process input image
    imgs_in = process_image(image, totensor)
    imgs_in = rearrange(imgs_in.unsqueeze(0).unsqueeze(0), "B Nv C H W -> (B Nv) C H W")

    generator = torch.Generator(device=device).manual_seed(seed)

    with torch.autocast("cuda", dtype=weight_dtype):
        imgs_in = imgs_in.to(device)
        out = pipeline(
            prompt=prompts,
            image=imgs_in.to(weight_dtype),
            generator=generator,
            num_inference_steps=num_inference_steps,
            camera_matrixs=camera_matrixs.to(weight_dtype),
            prompt_ids=prompt_ids,
            height=val_height,
            width=val_width,
            unet_condition_type=unet_condition_type,
            pose_guider=None,
            pose_image=pose_imgs_in,
            use_noise=use_noise,
            use_shifted_noise=use_shifted_noise,
            **validation
        ).videos
        out = rearrange(out, "B C f H W -> (B f) C H W", f=validation['video_length'])

    # Convert to PIL images
    image_outputs = []
    for bs in range(4):
        img_buf = io.BytesIO()
        save_image(out[bs], img_buf, format='PNG')
        img_buf.seek(0)
        img = Image.open(img_buf)
        image_outputs.append(img)

    torch.cuda.empty_cache()
    return image_outputs


def preprocess_image(image_path: str) -> Image.Image:
    """Load and preprocess input image."""
    image = Image.open(image_path).convert('RGBA')
    return image


def remove_background(image: Image.Image) -> Image.Image:
    """Remove background using anime-seg."""
    try:
        import cv2
        import onnxruntime as rt
        from huggingface_hub import hf_hub_download
        from rm_anime_bg.cli import get_mask, SCALE

        session_infer_path = hf_hub_download(
            repo_id="skytnt/anime-seg", filename="isnetis.onnx",
        )
        providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in rt.get_available_providers():
            providers = ["CUDAExecutionProvider"]

        session_infer = rt.InferenceSession(session_infer_path, providers=providers)

        img = np.array(image)
        if img.shape[-1] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)

        mask = get_mask(session_infer, img)
        mask[mask < 0.1] = 0.0
        mask[mask > 0.9] = 1.0

        img_after = (mask * img + SCALE * (1 - mask)).astype(np.uint8)
        mask = (mask * SCALE).astype(np.uint8)
        img_after = np.concatenate([img_after, mask], axis=2, dtype=np.uint8)

        return Image.fromarray(img_after)
    except Exception as e:
        print(f"Warning: Background removal failed: {e}")
        return image


def save_outputs(
    images: list,
    output_dir: str,
    name: str,
    format: str = 'separate',
    trigger: str = None
):
    """Save generated images."""
    os.makedirs(output_dir, exist_ok=True)

    if trigger:
        prefix = f"{trigger}_"
    else:
        prefix = f"{name}_"

    if format == 'tile':
        # Create tile image (2x2 grid)
        tile_width = images[0].width * 2
        tile_height = images[0].height * 2
        tile = Image.new('RGB', (tile_width, tile_height))

        positions = [(0, 0), (images[0].width, 0), (0, images[0].height), (images[0].width, images[0].height)]
        for img, pos in zip(images, positions):
            tile.paste(img, pos)

        tile_path = os.path.join(output_dir, f"{prefix}tile.png")
        tile.save(tile_path)
        print(f"Saved: {tile_path}")
    else:
        # Save separate files
        subdir = os.path.join(output_dir, name)
        os.makedirs(subdir, exist_ok=True)

        for img, view in zip(images, VIEW_NAMES):
            if trigger:
                filename = f"{trigger}_{view}.png"
            else:
                filename = f"{view}.png"

            filepath = os.path.join(subdir, filename)
            img.save(filepath)
            print(f"Saved: {filepath}")


def main():
    parser = argparse.ArgumentParser(
        description='Generate multi-view images from a single anime character image'
    )
    parser.add_argument(
        '--input', '-i',
        required=True,
        help='Path to input image'
    )
    parser.add_argument(
        '--output_dir', '-o',
        default='/output',
        help='Output directory (default: /output)'
    )
    parser.add_argument(
        '--format', '-f',
        choices=['separate', 'tile'],
        default='separate',
        help='Output format: separate files or tile image (default: separate)'
    )
    parser.add_argument(
        '--trigger', '-t',
        default=None,
        help='Trigger word prefix for LoRA training filenames'
    )
    parser.add_argument(
        '--seed', '-s',
        type=int,
        default=42,
        help='Random seed (default: 42)'
    )
    parser.add_argument(
        '--steps',
        type=int,
        default=40,
        help='Number of inference steps (default: 40)'
    )
    parser.add_argument(
        '--no-bg-remove',
        action='store_true',
        help='Skip background removal'
    )

    args = parser.parse_args()

    # Validate input
    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    # Get image name without extension
    input_name = Path(args.input).stem

    print(f"Processing: {args.input}")
    print(f"Output directory: {args.output_dir}")
    print(f"Format: {args.format}")
    print(f"Seed: {args.seed}")
    print(f"Steps: {args.steps}")

    # Load pipeline
    print("Loading CharacterGen pipeline...")
    components = load_pipeline()

    # Preprocess image
    print("Preprocessing image...")
    image = preprocess_image(args.input)

    # Remove background if requested
    if not args.no_bg_remove:
        print("Removing background...")
        image = remove_background(image)

    # Generate views
    print("Generating multi-view images...")
    images = generate_views(
        components,
        image,
        seed=args.seed,
        num_inference_steps=args.steps,
    )

    # Save outputs
    print("Saving outputs...")
    save_outputs(
        images,
        args.output_dir,
        input_name,
        format=args.format,
        trigger=args.trigger
    )

    print("Done!")


if __name__ == '__main__':
    main()
