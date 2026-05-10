# utils/metrics.py
from sklearn.metrics import accuracy_score, f1_score, classification_report


def compute_metrics(preds, labels):
    acc = accuracy_score(labels, preds)
    # Macro F1
    macro_f1 = f1_score(labels, preds, average='macro')
    # Weighted F1
    weighted_f1 = f1_score(labels, preds, average='weighted')

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1
    }


#def get_detailed_report(preds, labels):
    return classification_report(labels, preds, digits=4)