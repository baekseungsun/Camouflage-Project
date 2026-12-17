# code for secondary screening after filtering imgs 95th percentile of diagonal ratio
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from pycocotools.coco import COCO
from filter_selected import crop_mask

coco = COCO('annotations/selected_instances.json')

json_path = 'data_generation/filtered.json'

with open(json_path, 'r') as f:
    filtered = json.load(f)

# Create screening queue
queue = [
    (animal, ann_id)
    for animal, ann_ids in filtered.items()
    for ann_id in ann_ids
]

index = 0
history = []

fig, ax = plt.subplots(figsize=(7, 7))
plt.subplots_adjust(bottom=0.18)


def save():
    with open(json_path, 'w') as f:
        json.dump(filtered, f, indent=4)


def show():
    ax.clear()

    if index >= len(queue):
        ax.set_title('Screening Complete')
        ax.axis('off')
        fig.canvas.draw_idle()
        return

    animal, ann_id = queue[index]

    ann = coco.loadAnns([ann_id])[0]
    mask = coco.annToMask(ann)
    mask = crop_mask(mask)

    ax.imshow(mask, cmap='gray_r', vmin=0, vmax=1)
    ax.set_title(
        f'{animal.upper()} | ID: {ann_id}\n'
        f'{index + 1}/{len(queue)} | '
        f'Remaining {animal}: {len(filtered[animal])}'
    )

    ax.axis('off')
    fig.canvas.draw_idle()


def accept(event=None):
    global index

    if index >= len(queue):
        return

    history.append(('accept', index, None))
    index += 1
    show()


def reject(event=None):
    global index

    if index >= len(queue):
        return

    animal, ann_id = queue[index]

    position = filtered[animal].index(ann_id)
    filtered[animal].remove(ann_id)

    history.append(('reject', index, position))

    save()

    index += 1
    show()


def undo(event=None):
    global index

    if not history:
        return

    action, prev_index, position = history.pop()

    index = prev_index

    if action == 'reject':
        animal, ann_id = queue[index]
        filtered[animal].insert(position, ann_id)
        save()

    show()


def on_key(event):
    if event.key == 'd':
        accept()
    elif event.key == 'a':
        reject()
    elif event.key == 'z':
        undo()
    elif event.key == 'q':
        plt.close(fig)


# Buttons
ax_reject = plt.axes([0.15, 0.05, 0.30, 0.08])
ax_accept = plt.axes([0.55, 0.05, 0.30, 0.08])

btn_reject = Button(ax_reject, 'Reject (A)')
btn_accept = Button(ax_accept, 'Accept (D)')

btn_reject.on_clicked(reject)
btn_accept.on_clicked(accept)

fig.canvas.mpl_connect('key_press_event', on_key)

show()
plt.show()