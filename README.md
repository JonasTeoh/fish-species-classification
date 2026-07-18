# Fish Species Classification

A machine-learning project that classifies images of fish into **six species**,
comparing three approaches — a **Convolutional Neural Network (CNN)**, **K-Nearest
Neighbours (KNN)**, and a **Support Vector Machine (SVM)**.

Built as the group project for **Data Mining (BIT33603)** at Universiti Tun
Hussein Onn Malaysia (UTHM), Year 3 Semester 2.

## Species

Six commonly-caught fish:

- Belanak (*Mugil cephalus*)
- Cakalang (*Katsuwonus pelamis*)
- Kakap Merah (*Lutjanus malabaricus*)
- Kuwe (*Caranx ignobilis*)
- Tongkol (*Euthynnus affinis*)
- Trevally Putih (*Pseudocaranx dentex*)

## Models

| Script | Model | Approach |
|--------|-------|----------|
| `cnn_fish_species.py` | CNN (TensorFlow/Keras) | Learns features directly from the images |
| `knn_fish_species.py` | KNN (scikit-learn) | Classifies from flattened pixel features |
| `svm_fish_species.py` | SVM (scikit-learn) | Classifies from extracted image features |

Each script trains on a 70/30 stratified split and reports accuracy, precision,
recall, F1, a confusion matrix, and ROC/AUC.

## Dataset

The image dataset (labelled via a `_classes.csv` one-hot file) is **not committed**
— it's large and sourced separately. Place it in a folder named **`Fish Dataset 2`**
in the project root, with an `all/` subfolder containing the images and
`_classes.csv`. The original dataset was prepared with **Roboflow**.

## Getting started

```sh
pip install -r requirements.txt

# put the dataset in ./Fish Dataset 2/all/ (images + _classes.csv), then:
python cnn_fish_species.py
python knn_fish_species.py
python svm_fish_species.py
```

> A Year 3 group project (Group 2), preserved as submitted — the dataset and
> trained models are excluded (see `.gitignore`).
