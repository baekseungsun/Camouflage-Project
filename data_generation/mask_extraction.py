# %%
from pycocotools.coco import COCO
import matplotlib.pyplot as plt

coco = COCO('../annotations/instances_train2017.json')

# %%
cat_ids = coco.getCatIds(catNms=['elephant'])
# only imgs with big enuf foreground obj
ann_ids = coco.getAnnIds(catIds=cat_ids, areaRng=[10000, float('inf')], iscrowd=False)

anns = coco.loadAnns(ann_ids)

# %%
# filter images where the obj is either truncated or segmented(occlusion)
def is_truncated_or_segmented(ann):
    img_info = coco.loadImgs(ann['image_id'])[0]
    W = img_info['width']
    H = img_info['height']
    x, y, w, h = ann['bbox']

    segmented = False
    truncated = False

    # if segmentation>1, means that the object is split into two due to occlusion
    # notice this does not cover ALL occluded cases
    if len(ann['segmentation']) > 1:
        segmented = True
    
    margin = 5 
    #margin in case of unmatching annotation w/h
    if x <= margin or y <= margin or x+w >= W-margin or y+h >= H-margin:
        truncated = True

    return segmented or truncated
    
anns = [
    ann for ann in anns
    if not is_truncated_or_segmented(ann)
]
# %%
for i in range(50):
    ann = anns[i]
    mask = coco.annToMask(ann)
    plt.imshow(mask, cmap='gray_r')
    print(i)
    plt.show()

# %%
# to see original image
from PIL import Image
from urllib.request import urlopen


img_info = coco.loadImgs(ann['image_id'])[0]
img = Image.open(urlopen(img_info['coco_url'])).convert('RGB')

plt.imshow(img)
plt.axis('off')
plt.show()

# %%
# view original image with bounding box
from PIL import Image
from urllib.request import urlopen
import matplotlib.patches as patches

ann = anns[32]

# original image 
img_info = coco.loadImgs(ann['image_id'])[0]
img = Image.open(urlopen(img_info['coco_url']))

# Bounding Box info
x, y, w, h = ann['bbox']

# display img
fig, ax = plt.subplots()
ax.imshow(img)

# Create bounding box with color to display
bbox = patches.Rectangle(
    (x, y), w, h,
    linewidth=2,
    edgecolor='red',
    facecolor='none'
)

# add bounding box to img
ax.add_patch(bbox)

plt.show()

# %%
# check number of annotations (data count)
from collections import Counter

counts = Counter(ann['category_id'] for ann in anns)

for cat_id, count in counts.most_common():
    name = coco.loadCats(cat_id)[0]['name']
    print(f'{name}: {count}')

# %%
%matplotlib qt
# %%
# Manual Silhouette Screening
import matplotlib
import matplotlib.pyplot as plt
import json
import random
from pathlib import Path

# Prevent conflict with matplotlib keyboard shortcuts
matplotlib.rcParams['keymap.quit'] = []
matplotlib.rcParams['keymap.back'] = []
matplotlib.rcParams['keymap.forward'] = []

# Settings
TARGET = 700
SAVE_PATH = Path('screening_results.json')

# Randomize annotation order
screening_anns = anns.copy()
random.Random(42).shuffle(screening_anns)

# Load previous screening results
if SAVE_PATH.exists():
    with open(SAVE_PATH, 'r') as f:
        results = json.load(f)
else:
    results = {}

# Identify current class
cat_id = screening_anns[0]['category_id']
class_name = coco.loadCats(cat_id)[0]['name']

if class_name not in results:
    results[class_name] = {
        'accepted': [],
        'rejected': [],
        'history': []
    }

accepted = results[class_name]['accepted']
rejected = results[class_name]['rejected']
history = results[class_name]['history']

# Create figure
fig, ax = plt.subplots(figsize=(7, 7))

current_ann = None


# Save screening results
def save_results():
    with open(SAVE_PATH, 'w') as f:
        json.dump(results, f, indent=4)


# Display next unreviewed annotation
def show_next():
    global current_ann

    ax.clear()
    current_ann = None

    if len(accepted) >= TARGET:
        save_results()
        plt.close(fig)
        print(f'{class_name}: Screening complete!')
        return

    reviewed = set(accepted + rejected)

    for ann in screening_anns:
        if ann['id'] not in reviewed:
            current_ann = ann
            break

    if current_ann is None:
        save_results()
        plt.close(fig)
        print('No more annotations.')
        return

    mask = coco.annToMask(current_ann)

    ax.imshow(mask, cmap='gray_r', vmin=0, vmax=1)
    ax.axis('off')

    ax.set_title(
        f'{class_name.upper()}\n'
        f'Accepted: {len(accepted)}/{TARGET} | '
        f'Rejected: {len(rejected)}\n'
        f'Reviewed: {len(reviewed)}/{len(screening_anns)}\n'
        f'Annotation ID: {current_ann["id"]}\n\n'
        f'A: Reject | D: Accept | Z: Undo | Q: Quit',
        fontsize=12
    )

    fig.canvas.draw_idle()


# Handle keyboard input
def on_key(event):
    if event.key == 'q':
        save_results()
        plt.close(fig)
        return

    if event.key == 'z':
        if history:
            last_id, last_action = history.pop()

            if last_action == 'accepted':
                accepted.remove(last_id)
            else:
                rejected.remove(last_id)

            save_results()
            show_next()

        return

    if current_ann is None:
        return

    ann_id = current_ann['id']

    if event.key == 'd':
        accepted.append(ann_id)
        history.append([ann_id, 'accepted'])

    elif event.key == 'a':
        rejected.append(ann_id)
        history.append([ann_id, 'rejected'])

    else:
        return

    save_results()
    show_next()


# Connect keyboard events
fig.canvas.mpl_connect('key_press_event', on_key)

# Start screening
show_next()
plt.show()
# %%
