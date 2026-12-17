# create confusion matrix heatmap with test result as input
import json
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns


def plot_confusion_matrix(json_path):
    with open(json_path, 'r') as f:
        results = json.load(f)

    labels = [item['label'] for item in results]
    preds = [item['pred'] for item in results]

    class_names = ['bird', 'dog', 'elephant', 'giraffe', 'horse']

    # rows: predictions, columns: labels
    cm = confusion_matrix(labels, preds, labels=range(5)).T

    plt.figure(figsize=(7, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.xlabel('Label')
    plt.ylabel('Prediction')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.show()

plot_confusion_matrix('results/test/baseline_resnet18_run07.json')