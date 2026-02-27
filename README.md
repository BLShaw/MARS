# MARS - Military Aircraft Recognition System

A deep learning image classifier that identifies **96 military aircraft types** using **EfficientNetB3**, with a configurable **Friend/Foe (IFF)** threat assessment layer.



## How It Works

1. **Input** — Feed an image to the model
2. **Classify** — Model predicts the aircraft type with a confidence score
3. **IFF Lookup** — If confidence ≥ 70%, the predicted class is looked up in `iff_config.json` and tagged as **Friendly**, **Allied**, **Hostile**, or **Unclassified**

## Training

The model is trained using the [Military Aircraft Detection Dataset](https://www.kaggle.com/datasets/a2015003713/militaryaircraftdetectiondataset) dataset:

1. **Warm-Up** — Train custom head with frozen backbone (6 epochs)
2. **Fine-Tuning** — Unfreeze and train full model at low LR (50 epochs)

Key techniques: pHash sanitization (anti-leakage), probability-based oversampling (class balance), and data augmentation.

## Results

| Metric | Score |
|--------|-------|
| Top-1 Accuracy | 88.67% |
| Top-3 Accuracy | 94.97% |
| Top-5 Accuracy | 96.57% |

## Requirements

```
pip install -r requirements.txt
```
