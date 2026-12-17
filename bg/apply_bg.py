# apply generated bg to the silhouette_canvas images
import numpy as np
from PIL import Image

def apply_bg(silhouette, bg):
    silhouette = np.array(silhouette.convert('RGB'))
    bg = np.array(bg.convert('RGB'))

    if silhouette.shape != bg.shape:
        raise ValueError('Image sizes do not match')

    # extract foreground mask
    mask = silhouette[:, :, 0] < 128

    # copy generated background
    result = bg.copy()

    # place silhouette on background
    result[mask] = silhouette[mask]

    return Image.fromarray(result)

import matplotlib.pyplot as plt
from bg.generate_bg import generate_bg


def main():
    # as example
    img_path = 'dataset/silhouette/test/giraffe/595193.png'

    silhouette = Image.open(img_path).convert('RGB')
    seed = 595193

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    axes[0].imshow(silhouette)
    axes[0].set_title('Original')
    axes[0].axis('off')

    for level in [1, 2, 3]:
        bg = generate_bg(level, seed=seed)
        result = apply_bg(silhouette, bg)

        axes[level].imshow(result)
        axes[level].set_title(f'BG Level {level}')
        axes[level].axis('off')

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()