import os
import torch
from torchvision.datasets import CIFAR10
from PIL import Image
import shutil

# Define the directory to save the tiles
output_dir = "cifar10_tiles"
if os.path.exists(output_dir):
    shutil.rmtree(output_dir)

os.makedirs(output_dir)

# Download the CIFAR-10 training dataset
# The images will be downloaded to a 'data' directory by default
# Setting download=True will download it if it's not already there
print("Downloading CIFAR-10 dataset...")
cifar10_dataset = CIFAR10(root="./data", train=True, download=True)
print("Download complete.")

# Loop through the dataset and save each image as a PNG file
print(f"Saving {len(cifar10_dataset)} images to '{output_dir}'...")
labels = [2, 3, 4, 5]  # birds, cats, deer, dogs
for i, (image_pil, label) in enumerate(cifar10_dataset):
    if label not in labels:
        continue
    # The image is already a PIL Image object, which is convenient
    file_path = os.path.join(output_dir, f"tile_{i:05d}.png")
    image_pil.save(file_path)

print("All tiles have been saved!")
