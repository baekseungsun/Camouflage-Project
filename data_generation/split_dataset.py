import json
import random
import os
from PIL import Image
from pycocotools.coco import COCO
from to_canvas import resize, place_on_canvas

# ONE USE function, random select 400 out of secondary screened silhouettes
# create final_400 json
def select_final_400():   
    random.seed(42)

    with open('data_generation/filtered.json', 'r') as f:
        filtered = json.load(f)

    selected_for_use = {
        # go thru each animal, select 400 ann_ids randomly for use
        animal: random.sample(ann_ids, 400)
        for animal, ann_ids in filtered.items() 
    } 
    # create final set of 400 silhouettes
    with open('data_generation/final_400.json', 'w') as f:
        json.dump(selected_for_use, f, indent=4)

    for animal, ann_ids in selected_for_use.items():
        print(animal, len(ann_ids))

# ONE USE function, split the 400 secondary screened silhouettes as train val test
# for each animal, 280 train, 40 val, 80 test silhouettes. 7:1:2 ratio
def split_dataset():
    random.seed(42)
    with open('data_generation/final_400.json', 'r') as f:
        selected_for_use = json.load(f)

    # split the selected final 400 to train, val, test sets
    dataset_split = {
        'train': {},
        'val': {},
        'test': {}
    }

    for animal, ann_ids in selected_for_use.items():
        shuffled = ann_ids.copy()
        random.shuffle(shuffled)
        # randomly split data in 7:1:2 ratio for each animal
        dataset_split['train'][animal] = shuffled[:280]
        dataset_split['val'][animal] = shuffled[280:320]
        dataset_split['test'][animal] = shuffled[320:]  

    # new json with split dataset
    with open('data_generation/dataset_split.json', 'w') as f:
        json.dump(dataset_split, f, indent=4)

    for split, animals in dataset_split.items():
        print(split)

        for animal, ann_ids in animals.items():
            print(animal, len(ann_ids))

# create and save the silhouette_canvas image files according to animal and split
def create_silhouette_canvas(ratio):
    coco = COCO('annotations/selected_instances.json')

    with open('data_generation/dataset_split.json', 'r') as f:
        dataset_split = json.load(f)

        # for each split (train val test)
        for split, animals in dataset_split.items():
            # for each animal
            for animal, ann_ids in animals.items():
                # make directory
                folder_path = f'dataset/silhouette/{split}/{animal}'
                os.makedirs(folder_path, exist_ok=True)

                for ann_id in ann_ids:
                    # create silhouette_canvas for each ann_id
                    ann = coco.loadAnns(ann_id)[0]
                    mask = coco.annToMask(ann)
                    resized_silhouette = resize(mask, ratio)
                    silhouette_canvas = place_on_canvas(resized_silhouette)

                    # convert to black and white image using PIL
                    img = Image.fromarray(((1 - silhouette_canvas) * 255).astype('uint8'))   
                    # save image
                    img.save(f'{folder_path}/{ann_id}.png')

