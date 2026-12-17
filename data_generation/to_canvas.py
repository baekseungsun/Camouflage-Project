# after filtering the screened images by diagonal ratio, put on 224x224 canvas
# resize mask so that foreground to canvas ratio is as intended (def resize)
# put resized image mask onto a 224x224 canvas (def place_on_canvas)
# show canvas with image (def show_canvas)

import json
import numpy as np
import matplotlib.pyplot as plt
from filter_selected import crop_mask
from pycocotools.coco import COCO
from PIL import Image

coco = COCO('annotations/selected_instances.json')
with open('data_generation/filtered.json', 'r') as f:
    filtered = json.load(f)

animal_list = ['dog', 'bird', 'giraffe', 'horse', 'elephant']


# resize mask according to ratio using formula 
def resize(mask, ratio):
    cropped_mask = crop_mask(mask)
    h, w = cropped_mask.shape
    # f = foreground ratio of bbox
    f = cropped_mask.mean()
    h_new = round(224*np.sqrt((ratio * h) / (f * w)))
    w_new = round(224*np.sqrt((ratio * w) / (f * h)))
    
    # numpy array to pil iamge
    img = Image.fromarray(cropped_mask)
    # use nearest neighbor interpolation as images are bw
    resized_img = img.resize((w_new, h_new), Image.Resampling.NEAREST)

    return np.array(resized_img)

# place the resized mask on a 224x224 canvas
def place_on_canvas(resized_mask):
    # empty white (0) canvas
    canvas = np.zeros((224, 224), dtype=np.uint8)
    h, w = resized_mask.shape
    if h > 224 or w > 224 :
        raise ValueError("Exceeds canvas size")
    
    # mathematical center of canvas
    x = (224 - w) // 2
    y = (224 - h) // 2

    # replace hxw region of canvas with mask
    canvas[y:y+h, x:x+w] = resized_mask

    return canvas

# show resized mask
def show_resize(mask, ratio):
    cropped_mask = crop_mask(mask)
    resized_mask = resize(mask, ratio)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(cropped_mask, cmap='gray_r', vmin=0, vmax=1)
    axes[0].set_title(f"Before: {cropped_mask.shape}")

    axes[1].imshow(resized_mask, cmap='gray_r', vmin=0, vmax=1)
    axes[1].set_title(f"After: {resized_mask.shape}")

    plt.show()

# show canvas with mask
def show_canvas(mask, ratio):
    resized_mask = resize(mask, ratio)
    canvas = place_on_canvas(resized_mask)

    plt.imshow(canvas, cmap='gray_r', vmin=0, vmax=1)
    plt.title(f"Foreground ratio: {canvas.mean():.2%}")
    plt.show()
