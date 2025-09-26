from cs5330_week_3_b import compute_texture_signature, create_filter_bank, learn_textons
import os
import pickle
import numpy as np
from PIL import Image
import random
import pathlib

image_folder = pathlib.Path("Celebrity Faces Dataset")

def get_tile_images_data():
    tile_images_data = []
    image_list = list(image_folder.glob("*/*.jpg"))
    # image_list.extend(list(image_folder.glob("*/*.jpg")))
    image_count = len(image_list)
    random_indices = random.choices(range(image_count), k=min(image_count, 1000))
    print(f"Found {image_count} images, using {len(random_indices)}")
    for index in random_indices:
        file = image_list[index]
        image = Image.open(file)
        tile_images_data.append(image)
    return tile_images_data

if __name__ == "__main__":

    tile_images_data = get_tile_images_data()
    grayscale_tile_images_data = [np.array(image.convert("L").resize((32, 32))) for image in tile_images_data]

    filters, _ = create_filter_bank(filter_type="mixed")
    textons, filter_means, filter_stds = learn_textons(
        {"all_tiles": grayscale_tile_images_data},
        filters,
        n_textons=128,  # More textons can capture more detail
        pixels_per_image=1000,
        train_ratio=1,
    )

    tile_signature_database = []
    for tile_image in grayscale_tile_images_data:
        signature = compute_texture_signature(
            tile_image, filters, textons, filter_means, filter_stds
        )
        tile_signature_database.append(signature)

    with open("mosaic_assets.pkl", "wb") as f:
        pickle.dump(
            {
                "filters": filters,
                "textons": textons,
                "filter_means": filter_means,
                "filter_stds": filter_stds,
                "tile_database": tile_signature_database,
                "tile_images_data": tile_images_data,
            },
            f,
        )

    print("Mosaic assets saved!")
