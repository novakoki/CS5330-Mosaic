import pathlib
from PIL import Image
from app import create_mosaic, crop_to_multiple
import numpy as np
from skimage.metrics import structural_similarity, mean_squared_error
import csv
from tqdm import tqdm
import random


def eval_mosaic(src_image: Image.Image, mosaic: Image.Image):
    src_data = np.array(src_image)
    mosaic_data = np.array(mosaic)
    # Mean Squared Error
    mse = mean_squared_error(src_data, mosaic_data)

    # Structural Similarity Index
    ssim = structural_similarity(
        src_data, mosaic_data, multichannel=True, channel_axis=2
    )

    # greyscale mse
    src_data = np.array(src_image.convert("L"))
    mosaic_data = np.array(mosaic.convert("L"))
    greyscale_mse = mean_squared_error(src_data, mosaic_data)

    # greyscale ssim
    greyscale_ssim = structural_similarity(src_data, mosaic_data, multichannel=False)

    print(f"Greyscale MSE: {greyscale_mse}, Greyscale SSIM: {greyscale_ssim}")

    return mse, ssim


if __name__ == "__main__":
    test_data_dir = "Celebrity Faces Dataset"
    test_data_dir = pathlib.Path(test_data_dir)

    test_data = list(test_data_dir.glob("*/*.jpg"))
    test_data = random.choices(test_data, k=10)
    eval_results = []

    for image_path in tqdm(test_data):
        image = Image.open(image_path)
        image = crop_to_multiple(image)
        mosaic = create_mosaic(image, complexity_threshold=10, max_tile_size=64, min_tile_size=8, top_k=1)
        # mosaic = image
        mse, ssim = eval_mosaic(image, mosaic)
        # print(f"Image: {image_path}, MSE: {mse}, SSIM: {ssim}")
        # exit()
        eval_results.append((image_path, mse, ssim))

    # Save eval results to a CSV file
    with open("eval_results.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(["Image Path", "MSE", "SSIM"])
        for image_path, mse, ssim in eval_results:
            writer.writerow([image_path, mse, ssim])
