import json
import os

def save_test_results(ids, preds, labels, confidences, save_path):
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)

    results = []

    if not (len(ids) == len(preds) == len(labels) == len(confidences)):
        raise ValueError('Input lengths do not match')

    for img_id, pred, label, confidence in zip(
        ids, preds, labels, confidences
    ):
        results.append({
            'id': int(img_id),
            'pred': int(pred),
            'label': int(label),
            'confidence': round(float(confidence), 6),
            'acc': bool(pred == label)
        })

    with open(save_path, 'w') as f:
        json.dump(results, f, indent=4)

    print(f'Test results saved to {save_path}')