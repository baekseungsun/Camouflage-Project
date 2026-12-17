# ONE USE file to place silhouettes on the 15 types of backgrounds with 0-4 camo levels`
# Saves a total of 24,000 (5x80x4x3x5) png files
import os
import sys
from pathlib import Path
from PIL import Image

# project root directory
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bg.apply_bg import apply_bg
from camo.apply_camo import apply_camo

SILHOUETTE_DIR = ROOT / 'dataset/silhouette/test'
BG_DIR = ROOT / 'bg/patterns'
SAVE_DIR = ROOT / 'dataset/camouflage'

ANIMALS = ['dog', 'bird', 'giraffe', 'horse', 'elephant']


def main():
    count = 0

    # load all 15 background patterns
    backgrounds = {}

    for bg_level in range(1, 4):
        for bg_type in range(1, 6):
            bg_path = (
                BG_DIR /
                f'bg_level{bg_level}' /
                f'type{bg_type}.png'
            )

            backgrounds[(bg_level, bg_type)] = (
                Image.open(bg_path).convert('RGB')
            )

    # iterate through all experimental conditions
    # camo level 0: no camo
    for camo_level in range(4):
        for bg_level in range(1, 4):
            for bg_type in range(1, 6):

                bg = backgrounds[(bg_level, bg_type)]

                for animal in ANIMALS:

                    # create output directory
                    save_dir = (
                        SAVE_DIR /
                        f'camo{camo_level}' /
                        f'bg_level{bg_level}' /
                        f'type{bg_type}' /
                        animal
                    )

                    os.makedirs(save_dir, exist_ok=True)

                    # load silhouettes
                    silhouette_paths = sorted(
                        (SILHOUETTE_DIR / animal).glob('*.png')
                    )

                    for silhouette_path in silhouette_paths:

                        ann_id = int(silhouette_path.stem)

                        silhouette = Image.open(
                            silhouette_path
                        ).convert('RGB')

                        # Level 0: background only
                        if camo_level == 0:
                            result = apply_bg(silhouette, bg)

                        # Level 1, 2, 3: background + camouflage
                        else:
                            result = apply_camo(
                                silhouette,
                                bg,
                                level=camo_level,
                                seed=ann_id
                            )

                        # preserve original annotation ID
                        save_path = save_dir / silhouette_path.name
                        result.save(save_path)

                        count += 1

                print(
                    f'Completed: camo{camo_level} / '
                    f'bg_level{bg_level} / '
                    f'type{bg_type} | '
                    f'Total saved: {count}'
                )

    print(f'\nTotal images saved: {count}')


if __name__ == '__main__':
    main()