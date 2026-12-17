import sys
import timm
from test_results import save_test_results
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'train'))

import torch
import torchvision
from train.train_baseline import load_silhouette_canvas, evaluate

# evaluate for test. Same as train eval but returns confidence (softmax result)
# and ann_id for each silhouette_canvas used
def evaluate_test(net, test_iter, loss, device):
    net.eval()

    test_loss_sum = 0
    test_num_wrong = 0
    test_num_total = 0

    test_ids = []
    test_preds = []
    test_labels = []
    test_confidences = []

    with torch.no_grad():
        for X, y in test_iter:
            X, y = X.to(device), y.to(device)

            # forward propagation
            y_hat = net(X)
            l = loss(y_hat, y)

            # prediction and confidence
            probs = torch.softmax(y_hat, dim=1)
            confidences, preds = probs.max(dim=1)

            # accumulate metrics
            test_loss_sum += l.item() * y.numel()
            test_num_wrong += (preds != y).sum().item()
            test_num_total += y.numel()

            # collect results
            test_preds.extend(preds.cpu().tolist())
            test_labels.extend(y.cpu().tolist())
            test_confidences.extend(confidences.cpu().tolist())

    # extract ann_ids from image paths
    for img_path, _ in test_iter.dataset.samples:
        test_ids.append(int(Path(img_path).stem))

    return (
        test_loss_sum,
        test_num_wrong,
        test_num_total,
        test_ids,
        test_preds,
        test_labels,
        test_confidences
    )

def main():
    print('Start testing')

    batch_size = 30

    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )
    print(f'Using device: {device}')

    # same transformation as training
    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # test dataloader
    test_iter = load_silhouette_canvas(
        batch_size, 'test', transform
    )

    # create ResNet18 architecture
    net = timm.create_model(
        'vit_small_patch16_224',
        pretrained=False,
        num_classes=4
    )

    # load trained model
    model_path = 'results/predictions/baseline_vit_small_4class_noise_run01.pth'

    net.load_state_dict(
        torch.load(
            model_path,
            map_location='cpu',
            weights_only=True
        )
    )

    net = net.to(device)

    # loss function
    loss = torch.nn.CrossEntropyLoss()

    # evaluate on test dataset
    (
        test_loss_sum,
        test_num_wrong,
        test_num_total,
        test_ids,
        test_preds,
        test_labels,
        test_confidences
    ) = evaluate_test(net, test_iter, loss, device)

    # calculate test metrics
    test_loss = test_loss_sum / test_num_total
    test_acc = 1 - test_num_wrong / test_num_total

    # save test results
    save_path = Path('results/test') / Path(model_path).with_suffix('.json').name

    save_test_results(
        test_ids,
        test_preds,
        test_labels,
        test_confidences,
        save_path
    )

    # print results
    print('=' * 40)
    print(f'Model: {model_path}')
    print(f'Test loss: {test_loss:.4f}')
    print(f'Test accuracy: {test_acc:.2%}')
    print(f'Test wrong: {test_num_wrong}/{test_num_total}')
    print('=' * 40)

if __name__ == '__main__':
    main()