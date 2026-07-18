import pandas as pd
import numpy as np
import cv2
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
from tqdm import tqdm
from sklearn.decomposition import PCA

# Load CSV
df = pd.read_csv('./Fish Dataset 2/all/_classes.csv')

# Clean column names and drop Unlabeled rows
df.columns = df.columns.str.strip()
df = df[df['Unlabeled'] != 1]

# Extract label from one-hot encoded columns
species_columns = [
    'Belanak (Mugil Cephalus)',
    'Cakalang (Katsuwonus Pelamis)',
    'Kakap Merah (Lutjanus Malabaricus)',
    'Kuwe (Caranx Ignobilis)',
    'Tongkol (Euthynnus Affinis)',
    'Trevally Putih (Pseudocaranx dentex)'
]
df['label'] = df[species_columns].idxmax(axis=1).str.strip()

# Image folder path
image_dir = './Fish Dataset 2/all/'
# Image preprocessing
image_size = (64, 64)  # Resize to 100x100

X = []
y = []

print("Loading images...")
for i, row in tqdm(df.iterrows(), total=len(df)):
    img_path = os.path.join(image_dir, row['filename'])
    if os.path.exists(img_path):
        img = cv2.imread(img_path)
        img = cv2.resize(img, image_size)
        img = img/255.0  # Convert to grayscale
        X.append(img.flatten())  # Flatten image to 1D vector
        y.append(row['label'])
    else:
        print(f"Image not found: {img_path}")

# Convert to NumPy arrays
X = np.array(X)
y = np.array(y)

# Encode labels to numeric
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Encode labels to numeric
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Optionally save the data
np.save('X_scaled.npy', X_scaled)
np.save('y_encoded.npy', y_encoded)

# PCA
pca = PCA(n_components=100)
X_pca = pca.fit_transform(X_scaled)

#70:30
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.30, random_state=42)

clf = SVC(kernel='linear')
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("🔹 70/30 Split Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=le.classes_))

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.40, random_state=42)

clf = SVC(kernel='linear')
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("🔹 60/40 Split Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=le.classes_))

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.50, random_state=42)

clf = SVC(kernel='linear')
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("🔹 50/50 Split Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=le.classes_))

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.60, random_state=42)

clf = SVC(kernel='linear')
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("🔹 40/60 Split Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=le.classes_))

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.70, random_state=42)

clf = SVC(kernel='linear')
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

print("🔹 30/70 Split Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=le.classes_))
