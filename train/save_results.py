import json
import os


# create new save path for each training run
def create_save_path(model_name):
    directory = 'results/predictions/'
    os.makedirs(directory, exist_ok=True)

    run = 1

    while True:
        save_path = f'{directory}/{model_name}_run{run:02d}.json'

        if not os.path.exists(save_path):
            return save_path

        run += 1


# save predictions and labels per epoch
def save_epoch_preds(epoch, train_preds, train_labels,
                     val_preds, val_labels, save_path):

    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)

    # load previously saved results
    if os.path.exists(save_path):
        with open(save_path, 'r') as f:
            results = json.load(f)
    else:
        results = {}

    # store current epoch results
    results[f'epoch_{epoch}'] = {
        'train': {
            'pred': train_preds,
            'label': train_labels
        },
        'val': {
            'pred': val_preds,
            'label': val_labels
        }
    }

    with open(save_path, 'w') as f:
        json.dump(results, f, indent=4)