import csv
import json
import torch
import torch.nn as nn
import timm

from pathlib import Path
from torchvision import models, transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader


# project root
ROOT = Path('/content/drive/MyDrive/Camouflage Project')


# paths
BASELINE_DIR = Path('/content/dataset/silhouette_4class/test')
CAMOUFLAGE_DIR = Path('/content/dataset/camouflage')
MODEL_PATH = ROOT / 'results/predictions/baseline_vit_small_4class_noise_run01.pth'
SAVE_DIR = ROOT / 'results/vit_4class'

BATCH_SIZE = 32
NUM_CLASSES = 4

DEVICE = torch.device(
    'cuda' if torch.cuda.is_available() else 'cpu'
)

# same preprocessing as baseline training
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ImageFolder that also returns image path
class TestDataset(ImageFolder):

    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        path = self.samples[index][0]

        return image, label, path


# load trained model
def load_model():

    net = timm.create_model(
        'vit_small_patch16_224',
        pretrained=False,
        num_classes=4
    )   

    net.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    )

    net = net.to(DEVICE)
    net.eval()

    return net


# evaluate one experimental condition
@torch.inference_mode()
def evaluate(
    net,
    dataset_path,
    bg_level,
    camo_level,
    bg_type,
    class_to_idx
):

    dataset = TestDataset(
        root=dataset_path,
        transform=transform
    )

    # ensure consistent class mapping
    if dataset.class_to_idx != class_to_idx:
        raise ValueError(
            f'Class mapping mismatch: {dataset_path}'
        )

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    classes = dataset.classes

    loss_fn = nn.CrossEntropyLoss(
        reduction='none'
    )

    results = []

    for images, labels, paths in dataloader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # forward propagation
        logits = net(images)

        # probabilities and predictions
        probs = torch.softmax(logits, dim=1)

        confidence, preds = probs.max(dim=1)

        # individual loss for each image
        losses = loss_fn(logits, labels)

        # move results to CPU
        probs = probs.cpu()
        preds = preds.cpu()
        labels = labels.cpu()
        confidence = confidence.cpu()
        losses = losses.cpu()

        # save individual predictions
        for i in range(len(labels)):

            ann_id = int(Path(paths[i]).stem)

            row = {
                'ann_id': ann_id,
                'label': classes[labels[i].item()],
                'bg_level': bg_level,
                'camo_level': camo_level,
                'bg_type': bg_type,
                'prediction': classes[preds[i].item()],
                'correct': int(preds[i] == labels[i]),
                'confidence': confidence[i].item(),
                'loss': losses[i].item()
            }

            # probability of each class
            for j, animal in enumerate(classes):
                row[f'prob_{animal}'] = probs[i, j].item()

            results.append(row)

    accuracy = sum(
        row['correct'] for row in results
    ) / len(results)

    avg_loss = sum(
        row['loss'] for row in results
    ) / len(results)

    print(
        f'BG {bg_level} | '
        f'Camo {camo_level} | '
        f'Type {bg_type} | '
        f'Accuracy: {accuracy:.2%} | '
        f'Loss: {avg_loss:.4f} | '
        f'N: {len(results)}'
    )

    return results


# save predictions to CSV
def save_predictions(results, save_path, append=False):

    if not results:
        raise ValueError('No results to save')

    save_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    mode = 'a' if append else 'w'

    write_header = (
        not append
        or not save_path.exists()
        or save_path.stat().st_size == 0
    )

    with open(
        save_path,
        mode,
        newline='',
        encoding='utf-8'
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys())
        )

        if write_header:
            writer.writeheader()

        writer.writerows(results)


# save experiment configuration
def save_config(class_to_idx, num_test_samples):

    config = {
        'model': 'vit_small',
        'checkpoint': str(MODEL_PATH.relative_to(ROOT)),
        'device': str(DEVICE),
        'batch_size': BATCH_SIZE,
        'num_classes': NUM_CLASSES,
        'class_to_idx': class_to_idx,
        'num_test_silhouettes': num_test_samples,
        'image_size': [224, 224],

        'normalization': {
            'mean': [0.485, 0.456, 0.406],
            'std': [0.229, 0.224, 0.225]
        },

        'background': {
            'levels': [1, 2, 3],
            'types_per_level': 5,
            'seeds': [42, 43, 44, 45, 46],
            'coverage': 0.2,
            'num_shapes': 36,
            'min_gap': 2
        },

        'camouflage': {
            'levels': [0, 1, 2, 3],
            'retention_ratios': {
                '0': 1.0,
                '1': 0.8,
                '2': 0.5,
                '3': 0.2
            },
            'contour_thickness': 3,
            'sigma': 4,
            'seed_method': 'annotation_id'
        }
    }

    with open(
        SAVE_DIR / 'experiment_config.json',
        'w',
        encoding='utf-8'
    ) as f:

        json.dump(config, f, indent=4)


def main():

    SAVE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print(f'Device: {DEVICE}')

    net = load_model()

    # determine class mapping from clean test set
    baseline_dataset = TestDataset(
        root=BASELINE_DIR,
        transform=transform
    )

    class_to_idx = baseline_dataset.class_to_idx

    print(f'Class mapping: {class_to_idx}')

    save_config(
        class_to_idx,
        len(baseline_dataset)
    )

    # 1. Clean baseline evaluation
    print('\n--- Baseline Test ---')

    baseline_results = evaluate(
        net=net,
        dataset_path=BASELINE_DIR,
        bg_level=0,
        camo_level=0,
        bg_type=0,
        class_to_idx=class_to_idx
    )

    save_predictions(
        baseline_results,
        SAVE_DIR / 'baseline_predictions.csv'
    )

    # 2. Camouflage evaluation
    print('\n--- Camouflage Test ---')

    save_path = SAVE_DIR / 'camouflage_predictions.csv'

    # remove previous results to prevent duplicates
    if save_path.exists():
        save_path.unlink()

    total_count = 0
    condition_count = 0

    for camo_level in range(4):
        for bg_level in range(1, 4):
            for bg_type in range(1, 6):

                dataset_path = (
                    CAMOUFLAGE_DIR /
                    f'camo{camo_level}' /
                    f'bg_level{bg_level}' /
                    f'type{bg_type}'
                )

                results = evaluate(
                    net=net,
                    dataset_path=dataset_path,
                    bg_level=bg_level,
                    camo_level=camo_level,
                    bg_type=bg_type,
                    class_to_idx=class_to_idx
                )

                # save immediately after each condition
                save_predictions(
                    results,
                    save_path,
                    append=True
                )

                total_count += len(results)
                condition_count += 1

                print(
                    f'Progress: {condition_count}/60 | '
                    f'Total saved: {total_count}\n'
                )

    print('\n--- Test Complete ---')
    print(f'Baseline samples: {len(baseline_results)}')
    print(f'Camouflage samples: {total_count}')
    print(f'Results saved to: {SAVE_DIR}')


if __name__ == '__main__':
    main()