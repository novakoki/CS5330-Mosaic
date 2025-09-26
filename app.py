import pickle
import gradio as gr
import numpy as np
from PIL import Image
import heapq
import random
from skimage import color

from cs5330_week_3_b import compute_texture_signature

with open("mosaic_assets.pkl", "rb") as f:
    data = pickle.load(f)
    filters = data["filters"]
    textons = data["textons"]
    filter_means = data["filter_means"]
    filter_stds = data["filter_stds"]
    tile_signature_database = data["tile_database"]
    tile_images_data = data["tile_images_data"]


def crop_to_multiple(image: Image.Image, base: int = 32) -> Image.Image:
    original_width, original_height = image.size

    # Calculate the new dimensions
    new_width = (original_width // base) * base
    new_height = (original_height // base) * base

    # Calculate cropping box coordinates
    left = (original_width - new_width) / 2
    top = (original_height - new_height) / 2
    right = (original_width + new_width) / 2
    bottom = (original_height + new_height) / 2

    # Crop the image
    cropped_image = image.crop((left, top, right, bottom))

    return cropped_image


def get_stdev(image: Image.Image, box: tuple) -> float:
    grayscaled_image = image.crop(box).convert("L")
    return np.std(grayscaled_image)


def get_tiles(
    image: Image.Image, box: tuple, complexity_threshold: int, min_tile_size: int
) -> list[tuple]:
    stdev = get_stdev(image, box)
    if stdev > complexity_threshold:
        # quad split if stddev is too high and we haven't reached the min tile size
        width, height = box[2] - box[0], box[3] - box[1]
        if width > min_tile_size and height > min_tile_size:
            next_boxes = [
                (box[0], box[1], box[0] + width // 2, box[1] + height // 2),
                (box[0] + width // 2, box[1], box[0] + width, box[1] + height // 2),
                (box[0], box[1] + height // 2, box[0] + width // 2, box[1] + height),
                (
                    box[0] + width // 2,
                    box[1] + height // 2,
                    box[0] + width,
                    box[1] + height,
                ),
            ]
            result = []
            for next_box in next_boxes:
                result.extend(
                    get_tiles(image, next_box, complexity_threshold, min_tile_size)
                )
            return result
        else:
            return [box]
    else:
        return [box]


def find_best_tile_match(image_patch: Image.Image, top_k: int = 5) -> Image.Image:
    """Finds the best matching tile from the library for a given image patch."""

    patch_signature = compute_texture_signature(
        np.array(image_patch.convert("L")), filters, textons, filter_means, filter_stds
    )

    distances = []
    for i, tile_signature in enumerate(tile_signature_database):
        distance = np.sum(np.abs(patch_signature - tile_signature))
        distances.append((distance, i))

    heapq.heapify(distances)
    return random.choice(
        [tile_images_data[i] for _, i in heapq.nsmallest(top_k, distances)]
    )


def transfer_color(
    original_cell: Image.Image, matched_tile: Image.Image
) -> Image.Image:
    lab_cell = color.rgb2lab(original_cell)
    lab_tile = color.rgb2lab(matched_tile)

    final_lab = np.zeros_like(lab_cell)
    final_lab[:, :, 0] = lab_tile[:, :, 0]  # Lightness from the matched tile (texture)
    final_lab[:, :, 1] = lab_cell[:, :, 1]  # 'a' channel from the original cell (color)
    final_lab[:, :, 2] = lab_cell[:, :, 2]  # 'b' channel from the original cell (color)

    final_rgb = color.lab2rgb(final_lab)

    return Image.fromarray((final_rgb * 255).astype(np.uint8))


def create_mosaic(
    input_image: Image.Image,
    complexity_threshold: int = 50,
    max_tile_size: int = 32,
    min_tile_size: int = 8,
    top_k: int = 1,
) -> Image.Image:
    output_image = Image.new("RGB", input_image.size)

    for left in range(0, input_image.width, max_tile_size):
        for top in range(0, input_image.height, max_tile_size):
            right = min(left + max_tile_size, input_image.width)
            bottom = min(top + max_tile_size, input_image.height)
            tiles = get_tiles(
                input_image,
                (left, top, right, bottom),
                complexity_threshold,
                min_tile_size,
            )
            for tile in tiles:
                # print(tile)
                original_tile_image = input_image.crop(tile)
                matched_tile_image = find_best_tile_match(original_tile_image, top_k).resize(
                    original_tile_image.size
                )
                final_tile_image = transfer_color(original_tile_image, matched_tile_image)
                output_image.paste(final_tile_image, tile)
                final_tile_image.close()

    return output_image


def main(
    input_image: Image.Image,
    complexity_threshold: int = 50,
    max_tile_size: int = 32,
    min_tile_size: int = 8,
    top_k: int = 1,
):
    from evaluate import eval_mosaic

    input_image = crop_to_multiple(input_image)

    mosaic_image = create_mosaic(
        input_image, complexity_threshold, max_tile_size, min_tile_size, top_k
    )
    mse, ssim = eval_mosaic(input_image, mosaic_image)
    return mosaic_image, mse, ssim


if __name__ == "__main__":
    # This creates the user interface
    interface = gr.Interface(
        fn=main,
        inputs=[
            gr.Image(type="pil", label="Upload Your Image"),
            gr.Slider(minimum=1, maximum=200, value=50, label="Detail Threshold"),
            gr.Slider(minimum=8, maximum=64, step=4, value=32, label="Max Tile Size"),
            gr.Slider(minimum=4, maximum=32, step=4, value=8, label="Min Tile Size"),
            gr.Slider(minimum=1, maximum=5, value=1, label="Top K matches"),
        ],
        outputs=[
            gr.Image(type="pil", label="Mosaic Result"),
            gr.Number(label="MSE"),
            gr.Number(label="SSIM"),
        ],
        title="Interactive Image Mosaic Generator",
    )

    interface.launch()
