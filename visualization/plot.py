import matplotlib.pyplot as plt


def plot_loss(train_loss_history, val_loss_history, save_path):
    epochs = range(1, len(train_loss_history) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_loss_history, label='Train Loss')
    plt.plot(epochs, val_loss_history, label='Validation Loss')

    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Train and Validation Loss')
    plt.legend()
    plt.grid(True)

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_num_wrong(train_wrong_history, val_wrong_history, save_path):
    epochs = range(1, len(train_wrong_history) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_wrong_history, label='Train Wrong')
    plt.plot(epochs, val_wrong_history, label='Validation Wrong')

    plt.xlabel('Epoch')
    plt.ylabel('Number of Wrong Predictions')
    plt.title('Train and Validation Errors')
    plt.legend()
    plt.grid(True)

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()