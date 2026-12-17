import json
import numpy as np
import matplotlib.pyplot as plt
from pycocotools.coco import COCO

# now use the selected instances instaed of the entire train2017
coco = COCO('annotations/selected_instances.json')
animal_list = ['dog', 'bird', 'giraffe', 'horse', 'elephant']

# crop object 
def crop_mask(mask):
    # check row by row for any pixel=1, save its row index
    rows = np.where(mask.any(axis=1))[0]
    # check col by col for any pixel=1, save its col index
    cols = np.where(mask.any(axis=0))[0]
    # tl: topleft, br: bottomright
    tl_x = cols[0]
    tl_y = rows[0]
    br_x = cols[-1]
    br_y = rows[-1]
    return mask[tl_y:br_y+1, tl_x:br_x+1]

# get the foreground area/total area ratio of cropped animal image
def ratio_stats(animals):
    animal_foreground_ratio = [] #1
    normalized_width = [] #2
    normalized_height = [] #3
    for animal in animals:
        ratio = [] #1
        width_ratio = [] #2
        height_ratio = [] #3
        cat_ids = coco.getCatIds(catNms=[animal])
        ann_ids = coco.getAnnIds(catIds=cat_ids)
        for i in range(len(ann_ids)):
            ann = coco.loadAnns(ann_ids[i])[0]
            mask = coco.annToMask(ann)
            cropped_mask = crop_mask(mask)
            ratio.append(cropped_mask.mean())
            width_ratio.append(cropped_mask.shape[1] / np.sqrt(cropped_mask.sum()))
            height_ratio.append(cropped_mask.shape[0] / np.sqrt(cropped_mask.sum()))
        print(np.percentile(height_ratio, 95))
        animal_foreground_ratio.append(round(float(np.mean(ratio)), 4))
        normalized_width.append(round(float(np.max(width_ratio)), 4))
        normalized_height.append(round(float(np.max(height_ratio)), 4))
    return animal_foreground_ratio, normalized_width, normalized_height

# filter the silhouettes of top 5 percent diagonal:area ratio 
def filter_outliers(animals):
    filtered = {}

    for animal in animals:
        diagonal_ratio = []

        cat_ids = coco.getCatIds(catNms=[animal])
        ann_ids = coco.getAnnIds(catIds=cat_ids)

        for ann_id in ann_ids:
            ann = coco.loadAnns(ann_id)[0]
            cropped_mask = crop_mask(coco.annToMask(ann))
            h, w = cropped_mask.shape
            area = cropped_mask.sum()
            # calculate diagonal ratio using pythagorean thrm
            diagonal_ratio.append(np.sqrt((h**2 + w**2) / area))
        
        # set threshold percentile 95
        threshold = np.percentile(diagonal_ratio, 95)
        filtered[animal] = []

        # filtering ann_ids with threshold
        for ann_id, diagonal in zip(ann_ids, diagonal_ratio):
            if diagonal <= threshold:
                filtered[animal].append(ann_id)
                
        """
        print(f"{animal}: {len(ann_ids)} -> {len(filtered[animal])}")
        print(f"Threshold: {threshold:.4f}")
        print(f"Max foreground ratio: {1 / threshold**2:.2%}")
        """

    return filtered

# create filtered json
filtered = filter_outliers(animal_list)
with open('data_generation/filtered.json', 'w') as f:
    json.dump(filtered, f, indent=4)