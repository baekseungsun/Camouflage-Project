# create selected_instnaces.json
import json
from pycocotools.coco import COCO

with open('data_generation/screening_results.json', 'r') as f:
    results = json.load(f)

animals = ['bird', 'dog', 'elephant', 'giraffe', 'horse']

selected = {}

for animal in animals:
    selected[animal] = results[animal]['accepted']

with open('data_generation/selected.json', 'w') as f:
    json.dump(selected, f, indent=4)

for animal in animals:
    print(animal, len(selected[animal]))


# get coco annotations of selected images
coco = COCO('annotations/instances_train2017.json')

with open('data_generation/selected.json', 'r') as f:
    selected = json.load(f)

# Collect all selected annotation IDs
ann_ids = []

for animal in selected:
    ann_ids.extend(selected[animal])

# Extract selected annotations
anns = coco.loadAnns(ann_ids)

# Extract corresponding image and category IDs
img_ids = list(set(ann['image_id'] for ann in anns))
cat_ids = list(set(ann['category_id'] for ann in anns))

# Create a smaller COCO dataset
subset = {
    'annotations': anns,
    'images': coco.loadImgs(img_ids),
    'categories': coco.loadCats(cat_ids)
}

with open('annotations/selected_instances.json', 'w') as f:
    json.dump(subset, f)