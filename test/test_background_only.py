import csv
import torch

from PIL import Image

from test.test_camouflage import (
    load_model,
    transform,
    DEVICE,
    ROOT
)

BG_DIR = ROOT / 'bg/patterns'
SAVE_PATH = ROOT / 'results/resnet18_4class/background_only.csv'

CLASSES = [
    'bird',
    'elephant',
    'giraffe',
    'horse'
]


@torch.inference_mode()
def main():

    net = load_model()
    results = []

    for bg_level in range(1, 4):
        for bg_type in range(1, 6):

            path = (
                BG_DIR /
                f'bg_level{bg_level}' /
                f'type{bg_type}.png'
            )

            image = Image.open(path).convert('RGB')
            image = transform(image).unsqueeze(0).to(DEVICE)

            logits = net(image)
            probs = torch.softmax(logits, dim=1)[0]

            confidence, pred = probs.max(dim=0)

            row = {
                'bg_level': bg_level,
                'bg_type': bg_type,
                'prediction': CLASSES[pred.item()],
                'confidence': confidence.item()
            }

            for i, animal in enumerate(CLASSES):
                row[f'prob_{animal}'] = probs[i].item()

            results.append(row)

            print(
                f'BG {bg_level} | '
                f'Type {bg_type} | '
                f'Prediction: {CLASSES[pred.item()]} | '
                f'Confidence: {confidence.item():.2%}'
            )

    SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(SAVE_PATH, 'w', newline='') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    print(f'\nResults saved to: {SAVE_PATH}')


if __name__ == '__main__':
    main()