# Brain Stroke Prediction

This repository contains a machine learning application for predicting brain strokes using clinical data and image scans.

## Dataset Structure

The image dataset directory (`dataset/image`) should contain two subfolders:
- `stroke` – images labeled as stroke
- `normal` *(or `nostroke`)* – images without stroke

The training script (`train_cnn.py`) automatically handles either `normal` or `nostroke` naming conventions.

Clinical data is stored in `dataset/clinical_data.csv`.

## Training

Activate your virtual environment and run:

```bash
python train_cnn.py
```

This will build and train a CNN model with class balancing and data augmentation.
