# Upload the ZIP file
#from google.colab import files
#uploaded = files.upload()
# Extract ZIP
#import zipfile
import os

#zip_filename = 'Fish Dataset.zip'  # Replace if filename is different
extract_path = r'./Fish Dataset 2'

dataset_folder = os.path.join(extract_path, 'all')
csv_path = os.path.join(dataset_folder, '_classes.csv')

# Install required packages
#pip install -q scikit-learn opencv-python-headless pandas

# Import libraries
import cv2
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report

# Load class labels from CSV
df = pd.read_csv(csv_path)

# Identify correct label column
label_columns = df.columns[1:-2]  # Exclude filename, Unlabeled, source

def get_label(row):
    for col in label_columns:
        if row[col] == 1:
            return col
    return 'Unlabeled'

df['label'] = df.apply(get_label, axis=1)
df = df[df['label'] != 'Unlabeled']  # Remove unlabeled data
# Extract average R, G, B features from each image
X = []
y = []

for i, row in tqdm(df.iterrows(), total=len(df)):
    img_path = os.path.join(dataset_folder, row['filename'])
    try:
        img = cv2.imread(img_path)
        img = cv2.resize(img, (64, 64))  # Resize for consistency
        avg_color_per_row = np.mean(img, axis=0)
        avg_color = np.mean(avg_color_per_row, axis=0)  # [B, G, R]
        avg_R = avg_color[2]
        avg_G = avg_color[1]
        avg_B = avg_color[0]
        X.append([avg_R, avg_G, avg_B])
        y.append(row['label'])
    except:
        print(f" Failed to load image: {img_path}")

X = np.array(X)
y = np.array(y)

# Normalize (center & scale) the R, G, B features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Encode class labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Train/test split 
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.3, random_state=123, stratify=y_encoded)
total_samples = len(X_scaled)
train_percent = (len(X_train) / total_samples) * 100
test_percent = (len(X_test) / total_samples) * 100

# Train KNN model (k = 5)
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# Make predictions and evaluate
y_pred = knn.predict(X_test)

print("Data Split:")
print(f"  Training = {train_percent:.0f}%  ({len(X_train)} samples)")
print(f"  Testing  = {test_percent:.0f}%  ({len(X_test)} samples)\n")
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))
