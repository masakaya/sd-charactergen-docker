#!/usr/bin/env python3
"""
CharacterGen 2D Stage Batch Inference Script
Generate multi-view images from all images in a directory.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List

# Import from inference_2d
from inference_2d import (
    load_pipeline,
    preprocess_image,
    remove_background,
    generate_views,
    save_outputs
)


# Supported image extensions
SUPPORTED_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}


def find_images(input_dir: str) -> List[Path]:
    """Find all supported image files in directory."""
    input_path = Path(input_dir)
    images = []

    for ext in SUPPORTED_EXTENSIONS:
        images.extend(input_path.glob(f'*{ext}'))
        images.extend(input_path.glob(f'*{ext.upper()}'))

    # Sort by name
    images.sort()

    # Filter out hidden files
    images = [img for img in images if not img.name.startswith('.')]

    return images


def main():
    parser = argparse.ArgumentParser(
        description='Batch generate multi-view images from anime character images'
    )
    parser.add_argument(
        '--input_dir', '-i',
        default='/input',
        help='Input directory containing images (default: /input)'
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
    parser.add_argument(
        '--continue-on-error',
        action='store_true',
        help='Continue processing if an image fails'
    )

    args = parser.parse_args()

    # Find images
    images = find_images(args.input_dir)

    if not images:
        print(f"No images found in {args.input_dir}")
        print(f"Supported formats: {', '.join(SUPPORTED_EXTENSIONS)}")
        sys.exit(1)

    print(f"Found {len(images)} images in {args.input_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Format: {args.format}")
    print(f"Seed: {args.seed}")
    print(f"Steps: {args.steps}")
    print()

    # Load pipeline once
    print("Loading CharacterGen pipeline...")
    components = load_pipeline()

    # Process each image
    successful = 0
    failed = 0

    for idx, image_path in enumerate(images, 1):
        print(f"\n[{idx}/{len(images)}] Processing: {image_path.name}")

        try:
            # Get image name without extension
            input_name = image_path.stem

            # Preprocess image
            image = preprocess_image(str(image_path))

            # Remove background if requested
            if not args.no_bg_remove:
                image = remove_background(image)

            # Generate views
            output_images = generate_views(
                components,
                image,
                seed=args.seed,
                num_inference_steps=args.steps,
            )

            # Save outputs
            save_outputs(
                output_images,
                args.output_dir,
                input_name,
                format=args.format,
                trigger=args.trigger
            )

            successful += 1

        except Exception as e:
            print(f"Error processing {image_path.name}: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

            if not args.continue_on_error:
                print("Stopping due to error. Use --continue-on-error to skip failed images.")
                sys.exit(1)

    # Summary
    print("\n" + "=" * 50)
    print(f"Batch processing complete!")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Output directory: {args.output_dir}")


if __name__ == '__main__':
    main()
