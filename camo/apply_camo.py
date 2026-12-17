import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, binary_erosion


CONTOUR_THICKNESS = 3
SIGMA = 2 # gaussian noise sigma

# contour and interior retention level by camo level
RETENTION_RATIOS = {
    1: (0.9, 0.9), 
    2: (0.8, 0.8),
    3: (0.7, 0.7)
}

# extract interior and contour regions, separate them
def extract_regions(silhouette):
    silhouette = np.array(silhouette.convert('L'))

    # original foreground mask
    foreground = silhouette < 128

    # extract interior region
    interior = binary_erosion(
        foreground,
        iterations=CONTOUR_THICKNESS
    )

    # extract contour region
    contour = foreground & ~interior

    return foreground, contour, interior

# create noise to apply
def generate_noise(shape, seed):
    rng = np.random.default_rng(seed)

    # generate random noise
    noise = rng.random(shape)

    # create spatially connected irregular patterns
    noise = gaussian_filter(noise, sigma=SIGMA)

    return noise


def retain_pixels(region, noise, ratio):
    # indices of pixels belonging to the region
    indices = np.flatnonzero(region)

    # number of pixels to retain
    num_retain = int(round(len(indices) * ratio))

    # noise values within the region
    values = noise.ravel()[indices]

    # sort pixels by noise value
    sorted_indices = indices[
        np.argsort(values, kind='stable')[::-1]
    ]

    # retain pixels with highest noise values
    retained = np.zeros(region.size, dtype=bool)

    retained[sorted_indices[:num_retain]] = True

    return retained.reshape(region.shape)


def generate_camo_mask(silhouette, level, seed=42):

    foreground, contour, interior = extract_regions(
        silhouette
    )

    # get contour and int ratio depending on level (1, 2, 3)
    contour_ratio, interior_ratio = RETENTION_RATIOS[level]

    # same noise field across camouflage levels
    noise = generate_noise(foreground.shape, seed)

    # determine retained contour pixels
    retained_contour = retain_pixels(
        contour,
        noise,
        contour_ratio
    )

    # determine retained interior pixels
    retained_interior = retain_pixels(
        interior,
        noise,
        interior_ratio
    )

    # combine both regions
    retained_mask = retained_contour | retained_interior

    return retained_mask


def apply_camo(silhouette, bg, level, seed=42):
    silhouette = np.array(silhouette.convert('RGB'))
    bg = np.array(bg.convert('RGB'))

    if silhouette.shape != bg.shape:
        raise ValueError('Image sizes do not match')

    # generate retained foreground mask
    retained_mask = generate_camo_mask(
        Image.fromarray(silhouette),
        level,
        seed
    )

    # use background as the base image
    result = bg.copy()

    # place only retained foreground pixels
    result[retained_mask] = silhouette[retained_mask]

    return Image.fromarray(result)

def main():
    import matplotlib.pyplot as plt
    from bg.generate_bg import generate_bg

    img_path = 'dataset/silhouette/test/elephant/581198.png'
    seed = 581198

    silhouette = Image.open(img_path).convert('RGB')

    fig, axes = plt.subplots(3, 3, figsize=(12, 12))

    for bg_level in [1, 2, 3]:

        # generate one background per complexity level
        bg = generate_bg(bg_level, seed=seed)

        for camo_level in [1, 2, 3]:

            result = apply_camo(
                silhouette,
                bg,
                camo_level,
                seed=seed
            )

            ax = axes[bg_level - 1, camo_level - 1]

            ax.imshow(result)
            ax.set_title(
                f'BG {bg_level} / Camo {camo_level}'
            )
            ax.axis('off')

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()