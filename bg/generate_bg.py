import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
from scipy.ndimage import binary_dilation

CANVAS_SIZE = 224
COVERAGE = 0.2 # how much of canvas covered with shapes
GRID_OPTIONS = [6] # nxn grid for level 1 bg. fix to 6
MIN_GAP = 2 # gap between shapes
MAX_ATTEMPTS = 2000 
MAX_RESTARTS = 20

# generate, rotate ellipse shape
def generate_ellipse(a, b, theta):
    # bounding box of rotated ellipse
    rx = int(np.ceil(np.sqrt(
        (a * np.cos(theta)) ** 2 +
        (b * np.sin(theta)) ** 2
    )))

    ry = int(np.ceil(np.sqrt(
        (a * np.sin(theta)) ** 2 +
        (b * np.cos(theta)) ** 2
    )))

    Y, X = np.mgrid[-ry:ry + 1, -rx:rx + 1]

    # rotated coordinates
    x_rot = X * np.cos(theta) + Y * np.sin(theta)
    y_rot = -X * np.sin(theta) + Y * np.cos(theta)

    mask = (
        (x_rot / a) ** 2 +
        (y_rot / b) ** 2
    ) <= 1

    return mask


def generate_masks(a, b, angles):
    target_area = CANVAS_SIZE ** 2 * COVERAGE
    # total area of the canvas to be covered with shapes

    low, high = 0.5, 2.0

    best_masks = None
    best_error = float('inf')

    # adjust actual pixel coverage before placement
    for _ in range(20):
        mid = (low + high) / 2

        masks = [
            generate_ellipse(
                a[i] * mid,
                b[i] * mid,
                angles[i]
            )
            for i in range(len(a))
        ]

        total_area = sum(
            np.count_nonzero(mask)
            for mask in masks
        )

        error = abs(total_area - target_area)

        if error < best_error:
            best_masks = masks
            best_error = error

        if total_area < target_area:
            low = mid
        else:
            high = mid

    return best_masks


def place_grid(masks, grid_size):
    occupied = np.zeros(
        (CANVAS_SIZE, CANVAS_SIZE),
        dtype=bool
    )
    
    cell_size = CANVAS_SIZE / grid_size

    for i, mask in enumerate(masks):
        row = i // grid_size
        col = i % grid_size

        cx = int((col + 0.5) * cell_size)
        cy = int((row + 0.5) * cell_size)

        h, w = mask.shape

        x = cx - w // 2
        y = cy - h // 2

        if (
            x < 0 or y < 0
            or x + w > CANVAS_SIZE
            or y + h > CANVAS_SIZE
        ):
            raise RuntimeError('Grid ellipse exceeds canvas')

        expanded = binary_dilation(
            occupied,
            structure=np.ones((3, 3), dtype=bool),
            iterations=MIN_GAP
        )

        if np.any(expanded[y:y + h, x:x + w] & mask):
            raise RuntimeError('Grid ellipses are too close')

        occupied[y:y + h, x:x + w] |= mask

    return occupied


def place_random(masks, rng):
    # place larger ellipses first
    masks = sorted(
        masks,
        key=lambda mask: np.count_nonzero(mask),
        reverse=True
    )

    for _ in range(MAX_RESTARTS):

        occupied = np.zeros(
            (CANVAS_SIZE, CANVAS_SIZE),
            dtype=bool
        )

        success = True

        for mask in masks:
            h, w = mask.shape

            # expand existing ellipses by minimum gap
            expanded = binary_dilation(
                occupied,
                structure=np.ones((3, 3), dtype=bool),
                iterations=MIN_GAP
            )

            placed = False

            for _ in range(MAX_ATTEMPTS):

                # random position within canvas
                x = rng.integers(
                    0, CANVAS_SIZE - w + 1
                )

                y = rng.integers(
                    0, CANVAS_SIZE - h + 1
                )

                # check overlap and minimum gap
                region = expanded[y:y + h, x:x + w]

                if np.any(region & mask):
                    continue

                # place ellipse
                occupied[y:y + h, x:x + w] |= mask

                placed = True
                break

            if not placed:
                success = False
                break

        if success:
            return occupied

    raise RuntimeError('Failed to place all ellipses')


def generate_bg(level, seed=42):
    if level not in [1, 2, 3]:
        raise ValueError('Level must be 1, 2, or 3')

    # independent random generators
    count_rng = np.random.default_rng(seed)
    rng = np.random.default_rng([seed, level, 0])
    position_rng = np.random.default_rng([seed, level, 1])

    # number of ellipses: 36
    grid_size = count_rng.choice(GRID_OPTIONS)
    num_shapes = grid_size ** 2

    # determine shape parameters by level
    if level == 1:
        sizes = rng.uniform(0.7, 1.3, num_shapes)
        ratios = np.full(num_shapes, 2.0)
        angles = np.zeros(num_shapes)

    elif level == 2:
        sizes = rng.uniform(0.7, 1.3, num_shapes)
        ratios = rng.uniform(1.5, 2.5, num_shapes)
        angles = np.zeros(num_shapes)

    else:
        sizes = rng.uniform(0.7, 1.3, num_shapes)
        ratios = rng.uniform(1.0, 4.0, num_shapes)
        angles = rng.uniform(0, np.pi, num_shapes)

    # determine ellipse axes
    a = sizes * np.sqrt(ratios)
    b = sizes / np.sqrt(ratios)

    # normalize theoretical coverage
    total_area = np.sum(np.pi * a * b)
    target_area = CANVAS_SIZE ** 2 * COVERAGE

    scale = np.sqrt(target_area / total_area)

    a *= scale
    b *= scale

    # generate ellipse masks with adjusted pixel coverage
    masks = generate_masks(a, b, angles)

    # determine ellipse positions
    if level == 1:
        occupied = place_grid(masks, grid_size)
    else:
        occupied = place_random(masks, position_rng)

    # create background
    bg = np.full(
        (CANVAS_SIZE, CANVAS_SIZE),
        255,
        dtype=np.uint8
    )

    bg[occupied] = 0

    return Image.fromarray(bg).convert('RGB')


def main():
    seeds = [42, 43, 44, 45, 46]

    fig, axes = plt.subplots(
        3, len(seeds),
        figsize=(15, 9)
    )

    for level in [1, 2, 3]:
        for col, seed in enumerate(seeds):
            bg = generate_bg(level, seed)

            coverage = np.mean(
                np.array(bg)[:, :, 0] == 0
            )

            ax = axes[level - 1, col]
            ax.imshow(bg)
            ax.set_title(
                f'Level {level}, Seed {seed}\n'
                f'Coverage: {coverage:.2%}'
            )
            ax.axis('off')

    plt.tight_layout()
    plt.show()

# save the 15 backgrounds for use
def save_backgrounds():
    seeds = [42, 43, 44, 45, 46]

    for level in [1, 2, 3]:
        save_dir = f'bg/patterns/bg_level{level}'
        os.makedirs(save_dir, exist_ok=True)

        for i, seed in enumerate(seeds, start=1):
            bg = generate_bg(level, seed)

            save_path = f'{save_dir}/type{i}.png'
            bg.save(save_path)

            coverage = np.mean(np.array(bg)[:, :, 0] == 0)

            print(f'Saved: {save_path} | Coverage: {coverage:.2%}')

if __name__ == '__main__':
    save_backgrounds()
