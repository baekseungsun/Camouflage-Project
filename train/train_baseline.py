import sys
import timm
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import random
import numpy as np
from PIL import Image, ImageDraw
import torch
import torchvision
from visualization.plot import plot_loss, plot_num_wrong
from train.save_results import save_epoch_preds, create_save_path

class RandomBackgroundNoise:
    def __init__(self, p=0.5, min_coverage=0.01, max_coverage=0.15):
        self.p = p
        self.min_coverage = min_coverage
        self.max_coverage = max_coverage

    def __call__(self, image):

        # keep clean image with probability 1-p
        if random.random() >= self.p:
            return image

        image = image.convert('RGB')
        img = np.array(image)

        h, w = img.shape[:2]

        # extract original animal silhouette
        foreground = img[:, :, 0] < 128

        # randomly select noise coverage and type
        coverage = random.uniform(
            self.min_coverage,
            self.max_coverage
        )

        noise_type = random.choice([
            'dots',
            'blobs',
            'lines'
        ])

        # create white background
        background = Image.new('L', (w, h), 255)
        draw = ImageDraw.Draw(background)

        target_pixels = int(h * w * coverage)

        # generate noise until target coverage is reached
        for _ in range(10000):

            x = random.randint(0, w - 1)
            y = random.randint(0, h - 1)

            if noise_type == 'dots':

                r = random.randint(1, 3)

                draw.ellipse(
                    (x-r, y-r, x+r, y+r),
                    fill=0
                )

            elif noise_type == 'blobs':

                points = [
                    (
                        x + random.randint(-10, 10),
                        y + random.randint(-10, 10)
                    )
                    for _ in range(6)
                ]

                draw.polygon(points, fill=0)

            elif noise_type == 'lines':

                dx = random.randint(-20, 20)
                dy = random.randint(-20, 20)

                draw.line(
                    (x, y, x+dx, y+dy),
                    fill=0,
                    width=random.randint(1, 4)
                )

            if np.count_nonzero(np.asarray(background) == 0) >= target_pixels:
                break

        # convert background to RGB
        result = np.array(background.convert('RGB'))

        # preserve original animal silhouette
        result[foreground] = img[foreground]

        return Image.fromarray(result)
    
# dataloader 
def load_silhouette_canvas(batch_size, split, transform):

    if Path('/content/dataset/silhouette_4class').exists(): #colab
        root = f'/content/dataset/silhouette_4class/{split}'
    else:
        root = f'dataset/silhouette_4class/{split}' #local

    dataset = torchvision.datasets.ImageFolder(
        root=root,
        transform=transform
    )

    # check class mapping and dataset size
    print(f'{split}: {dataset.class_to_idx}')
    print(f'{split}: {len(dataset)} images')

    assert dataset.class_to_idx == {
        'bird': 0,
        'elephant': 1,
        'giraffe': 2,
        'horse': 3
    }

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == 'train')
    )

    return dataloader

# train function for EACH BATCH 
# X given as [batchsize, 3, 224, 224] as rgb 3 channels, wxh=224x224
# output FC layer of resnet will be 5 as we are classifying as 5 classes
def train_batch(net, X, y, loss, trainer, device):
    X = X.to(device)
    y = y.to(device)
    net.train()
    trainer.zero_grad()
    pred = net(X)
    l = loss(pred, y)
    l.backward()
    trainer.step()
    train_loss_sum = l.item() * y.size(0)
    
    # pred.argmax(dim=1) would be the list of all predictions of a batch
    # compare with y, if wrong, true
    num_wrong = (pred.argmax(dim=1) != y).sum().item()
    num_total = y.size(0) #dim y: [batchsize,]
    return train_loss_sum, num_wrong, num_total, pred.argmax(dim=1).tolist(), y.tolist()

# repeat train_batch num_epoch x num_batches times
def train(net, train_iter, val_iter, loss, trainer, num_epochs, device, save_path):
    # net: neural network to be trained
    # train_iter: training dataloader, test_iter: testing dataloader
    # trainer: optimization (adam)
    # save_path: where to save predictions and labels data as json

    # store train stats each epoch
    train_loss_history = []
    train_acc_history = []
    train_wrong_history = []

    # store val stats each epoch
    val_loss_history = []
    val_acc_history = []
    val_wrong_history = []

    # checkpoint for best validation epoch
    best_val_loss = float('inf')
    model_save_path = Path(save_path).with_suffix('.pth')

    # keep track of the best model
    best_val_acc = -1.0
    best_epoch = 0
    for epoch in range(num_epochs):
        # model save path
        model_save_path = Path(save_path).with_suffix('.pth')
        model_save_path.parent.mkdir(parents=True, exist_ok=True)

        # each epoch stats
        epoch_loss_sum = 0
        epoch_num_wrong = 0
        epoch_num_total = 0

        # to save the predictions results and correct labels during training
        epoch_train_preds = []
        epoch_train_labels = []
        epoch_val_preds = []
        epoch_val_labels = []

        # one iteration of loop = one batch
        for i, (features, labels) in enumerate(train_iter):
            # train each batch
            train_loss_sum, num_wrong, num_total, batch_train_preds, batch_train_labels = train_batch(
                net, features, labels, loss, trainer, device
            )
            epoch_loss_sum += train_loss_sum
            epoch_num_wrong += num_wrong
            epoch_num_total += num_total

            # store predictions and labels 
            epoch_train_preds.extend(batch_train_preds)
            epoch_train_labels.extend(batch_train_labels)

        # store train data each epoch
        train_loss_history.append(epoch_loss_sum / epoch_num_total)
        train_acc_history.append(1 - epoch_num_wrong / epoch_num_total)
        train_wrong_history.append(epoch_num_wrong)

        # validaiton 
        # calculate val data
        # The repetition num_batches times for validation is alr in the evaluate function 
        val_loss_sum, val_num_wrong, val_num_total, epoch_val_preds, epoch_val_labels = evaluate(
            net, val_iter, loss, device
        )

        # store val data
        val_loss_history.append(val_loss_sum / val_num_total)
        val_acc_history.append(1 - val_num_wrong / val_num_total)
        val_wrong_history.append(val_num_wrong)
        # save the best model
        if val_acc_history[-1] > best_val_acc:
            best_val_acc = val_acc_history[-1]
            best_epoch = epoch + 1

            torch.save(net.state_dict(), model_save_path)
            print(f'Best model updated at epoch {best_epoch}')
            print(f'Best validation accuracy: {best_val_acc:.2%}')

        save_epoch_preds(
            epoch+1, epoch_train_preds, epoch_train_labels, epoch_val_preds, epoch_val_labels, save_path
            # epoch+1 to match index in console
        )

        print('=' * 40)
        print(f'Epoch {epoch+1}/{num_epochs}')
        print(f'Train loss: {train_loss_history[-1]:.4f}')
        print(f'Train accuracy: {train_acc_history[-1]:.2%}')
        print(f'Train wrong: {epoch_num_wrong}/{epoch_num_total}')
        print(f'Val loss: {val_loss_history[-1]:.4f}')
        print(f'Val accuracy: {val_acc_history[-1]:.2%}')
        print(f'Val wrong: {val_num_wrong}/{val_num_total}')
        print(f'Best epoch: {best_epoch}')
        print(f'Best validation accuracy: {best_val_acc:.2%}')
        print(f'Best model saved to: {model_save_path}')


    return (
        train_loss_history,
        train_acc_history,
        train_wrong_history,
        val_loss_history,
        val_acc_history,
        val_wrong_history
    )

# validation
def evaluate(net, val_iter, loss, device):
    net.eval()

    val_loss_sum = 0
    val_num_wrong = 0
    val_num_total = 0

    # save preds and labels per epoch of validation
    epoch_val_preds = []
    epoch_val_labels = []

    with torch.no_grad():
        # repeat for all batches
        for X, y in val_iter:
            X = X.to(device)
            y = y.to(device)

            pred = net(X)
            l = loss(pred, y)

            val_loss_sum += l.item() * y.size(0)
            val_num_wrong += (pred.argmax(dim=1) != y).sum().item()
            val_num_total += y.size(0)

            # convert to list and save predictions 
            epoch_val_preds.extend(pred.argmax(dim=1).tolist())
            epoch_val_labels.extend(y.tolist())

    return val_loss_sum, val_num_wrong, val_num_total, epoch_val_preds, epoch_val_labels

def main():
    print('Start training')
    #hyperparams
    batch_size= 30
    num_epochs = 30
    lr = 0.0001

    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )
    print(f'Using device: {device}')

    # training transformation
    train_transform = torchvision.transforms.Compose([
        RandomBackgroundNoise(
            p=0.5,
            min_coverage=0.01,
            max_coverage=0.15
        ),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # validation transformation
    val_transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # dataloaders
    train_iter = load_silhouette_canvas(
        batch_size, 'train', train_transform
    )

    val_iter = load_silhouette_canvas(
        batch_size, 'val', val_transform
    )  

    # get pretrained resnet18, change final fc layer for fine tuning
    # our fine tuning is an entire model (all layers) tuning
    net = timm.create_model(
        'vit_small_patch16_224',
        pretrained=True,
        num_classes=4
    )
    net = net.to(device)

    # loss and optimizer
    loss = torch.nn.CrossEntropyLoss()
    trainer = torch.optim.Adam(net.parameters(), lr=lr)

    # save results as new file each train
    save_path = create_save_path('baseline_vit_small_4class_noise')
    print(f'Results will be saved to: {save_path}')
    history = train(
        net, train_iter, val_iter,
        loss, trainer, num_epochs, device,
        save_path
    )

    # unpack history
    (
        train_loss_history,
        train_acc_history,
        train_wrong_history,
        val_loss_history,
        val_acc_history,
        val_wrong_history
    ) = history

    # plot
    plot_dir = Path('results/plots')
    plot_dir.mkdir(parents=True, exist_ok=True)

    run_name = Path(save_path).stem

    loss_plot_path = plot_dir / f'{run_name}_loss.png'
    wrong_plot_path = plot_dir / f'{run_name}_wrong.png'

    # save plots
    plot_loss(
        train_loss_history,
        val_loss_history,
        loss_plot_path
    )

    plot_num_wrong(
        train_wrong_history,
        val_wrong_history,
        wrong_plot_path
    )

    print(f'Loss plot saved to: {loss_plot_path}')
    print(f'Wrong plot saved to: {wrong_plot_path}')

if __name__ == '__main__':
    main()