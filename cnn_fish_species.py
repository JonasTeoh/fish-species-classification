import os
import pandas as pd
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from sklearn.preprocessing import label_binarize
from sklearn.metrics import auc
from tensorflow.keras.layers import Input
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping

# Root path
base_path = r'./Fish Dataset 2'

# Define class columns (update to match your exact column headers)
class_columns = [' Belanak (Mugil Cephalus)', ' Cakalang (Katsuwonus Pelamis)',
                 ' Kakap Merah (Lutjanus Malabaricus)', ' Kuwe (Caranx Ignobilis)',
                 ' Tongkol (Euthynnus Affinis)', ' Trevally Putih (Pseudocaranx dentex)']

# Load the combined dataset
def prepare_all_data():
    folder_path = os.path.join(base_path, 'all')
    csv_path = os.path.join(folder_path, '_classes.csv')
    df = pd.read_csv(csv_path)

    # Convert one-hot to single label
    def get_label(row):
        for col in class_columns:
            if row[col] == 1:
                return col
        return 'Unlabeled'
    
    df['label'] = df.apply(get_label, axis=1)
    df = df[df['label'] != 'Unlabeled']

    return df, folder_path

# Get full dataset and folder path
all_df, all_dir = prepare_all_data()

# Train-test split (70% train, 30% test)
train_df, test_df = train_test_split(all_df, test_size=0.3, stratify=all_df['label'], random_state=42)

# Image generators
datagen = ImageDataGenerator(
    rescale=1.0/255,
)

train_gen = datagen.flow_from_dataframe(
    train_df,
    directory=all_dir,
    x_col='filename',
    y_col='label',
    target_size=(64, 64),
    batch_size=32,
    class_mode='categorical',
    shuffle=True
)

test_gen = datagen.flow_from_dataframe(
    test_df,
    directory=all_dir,
    x_col='filename',
    y_col='label',
    target_size=(64, 64),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

# Fix this CNN model for multiclass
model = Sequential([
    Input(shape=(64, 64, 3)),
    Conv2D(32, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(6, activation='softmax')  # 6 classes
])

model.compile(
    optimizer=Adam(),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

#Train the model
history = model.fit(
    train_gen,
    steps_per_epoch=len(train_gen),
    epochs=20,
    validation_data=test_gen,
    validation_steps=len(test_gen)
)

#Evaluate the model on test data
model_evaluation = model.evaluate(
    test_gen,
    steps=len(test_gen)
)

test_loss, test_accuracy = model_evaluation
print(f"Test Loss: {test_loss}")
print(f"Test Accuracy: {test_accuracy}")

#Predictions on test data for additional metrics
predictions = model.predict(test_gen, steps=len(test_gen), verbose=1)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = test_gen.classes

# Print accuracy manually if needed
accuracy = np.mean(predicted_classes == true_classes)

# Classification report
print("Classification Report:")
print(classification_report(true_classes, predicted_classes, target_names=test_gen.class_indices.keys()))

#Calculate accuracy and error rate
accuracy = np.mean(predicted_classes == true_classes)
error_rate = 1 - accuracy

#Calculate precision, recall, and F1 score

#ROC and AUC
# Binarize true classes and predictions
true_classes_bin = label_binarize(true_classes, classes=list(range(len(test_gen.class_indices))))
predicted_scores = predictions  # Already softmax output

# Compute ROC and AUC for each class
for i, class_name in enumerate(test_gen.class_indices.keys()):
    fpr, tpr, _ = roc_curve(true_classes_bin[:, i], predicted_scores[:, i])
    auc_value = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{class_name} (AUC = {auc_value:.2f})")

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Multiclass')
plt.legend(loc="lower right")
plt.show()
