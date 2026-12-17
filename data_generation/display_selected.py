# visualize selected silhouettes after initial screening
# %%
from pycocotools.coco import COCO
import matplotlib.pyplot as plt
import json

# %%
coco = COCO('../annotations/instances_train2017.json')

with open('screening_results.json', 'r') as f:
    results = json.load(f)

# %%
# select the annotation id of chosen images of class
class_name = 'dog'
selected_ids = results[class_name]['accepted']
selected_anns = coco.loadAnns(selected_ids)

print(f'{class_name}: {len(selected_anns)} selected annotations')

# %%
fig, axes = plt.subplots(4, 5, figsize=(15, 12))

start = 20

for i, ax in enumerate(axes.flat):
    ax.axis('off')

    if start + i >= len(selected_anns):
        continue

    ann = selected_anns[start + i]
    mask = coco.annToMask(ann)

    ax.imshow(mask, cmap='gray_r', vmin=0, vmax=1)
    ax.set_title(f'Index: {start + i}')

plt.tight_layout()
plt.show()


