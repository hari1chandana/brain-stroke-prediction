"""
Fixed CNN Training with Proper Data Balancing
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import config

# Set random seeds
np.random.seed(config.RANDOM_STATE)
tf.random.set_seed(config.RANDOM_STATE)


class ImprovedStrokeCNN:
    """
    Improved CNN with proper balancing and training
    """
    
    def __init__(self):
        self.model = None
        self.history = None
        
    def build_model(self):
        """Build CNN architecture"""
        model = keras.Sequential([
            layers.Input(shape=(224, 224, 3)),
            
            # Block 1
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Block 2
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Block 3
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Block 4
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Dense layers
            layers.Flatten(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0001),
            loss='binary_crossentropy',
            metrics=['accuracy', 
                    keras.metrics.Precision(name='precision'),
                    keras.metrics.Recall(name='recall')]
        )
        
        self.model = model
        return model
    
    def prepare_balanced_data(self):
        """
        Prepare data with proper balancing
        """
        print("\n[*] Checking dataset balance...")
        
        # Count images
        stroke_dir = os.path.join(config.IMAGE_DIR, 'stroke')
        # the dataset originally used "normal" but some versions keep the folder name "nostroke"
        normal_dir = os.path.join(config.IMAGE_DIR, 'normal')
        if not os.path.isdir(normal_dir):
            alt = os.path.join(config.IMAGE_DIR, 'nostroke')
            if os.path.isdir(alt):
                print("[!] 'normal' directory not found, falling back to 'nostroke'.")
                normal_dir = alt
            else:
                raise FileNotFoundError(f"Neither 'normal' nor 'nostroke' directories exist in {config.IMAGE_DIR}")
        
        stroke_count = len([f for f in os.listdir(stroke_dir) if f.endswith(('.jpg', '.png', '.jpeg'))])
        normal_count = len([f for f in os.listdir(normal_dir) if f.endswith(('.jpg', '.png', '.jpeg'))])
        
        print(f"[*] Stroke images: {stroke_count}")
        print(f"[*] Normal images: {normal_count}")
        
        # Calculate class weights
        total = stroke_count + normal_count
        class_weight = {
            0: total / (2 * normal_count),  # normal
            1: total / (2 * stroke_count)   # stroke
        }
        
        print(f"[*] Class weights: {class_weight}")
        
        # Data augmentation with balanced sampling
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.15,
            zoom_range=0.15,
            horizontal_flip=True,
            fill_mode='nearest',
            validation_split=0.2
        )
        
        val_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2
        )
        
        # Training generator
        train_generator = train_datagen.flow_from_directory(
            config.IMAGE_DIR,
            target_size=(224, 224),
            batch_size=16,  # Smaller batch for better generalization
            class_mode='binary',
            subset='training',
            shuffle=True,
            seed=config.RANDOM_STATE
        )
        
        # Validation generator
        validation_generator = val_datagen.flow_from_directory(
            config.IMAGE_DIR,
            target_size=(224, 224),
            batch_size=16,
            class_mode='binary',
            subset='validation',
            shuffle=False,
            seed=config.RANDOM_STATE
        )
        
        print(f"\n[*] Training samples: {train_generator.samples}")
        print(f"[*] Validation samples: {validation_generator.samples}")
        print(f"[*] Class indices: {train_generator.class_indices}")
        
        return train_generator, validation_generator, class_weight
    
    def train(self, train_gen, val_gen, class_weight):
        """Train with balanced classes"""
        
        callbacks = [
            ModelCheckpoint(
                config.CNN_MODEL_PATH,
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        print("\n[*] Starting training with class balancing...")
        
        # use the configurable maximum number of epochs
        max_epochs = getattr(config, 'EPOCHS', 50)
        self.history = self.model.fit(
            train_gen,
            epochs=max_epochs,
            validation_data=val_gen,
            callbacks=callbacks,
            class_weight=class_weight,  # Important for balancing
            verbose=1
        )
        
        # report how many epochs were actually executed
        completed = len(self.history.history.get('loss', []))
        print(f"\n[*] Training finished after {completed} epoch{'s' if completed!=1 else ''} (max was {max_epochs}).")
        return self.history
    
    def plot_history(self):
        """Plot training history"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Train')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Val')
        axes[0, 0].set_title('Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss
        axes[0, 1].plot(self.history.history['loss'], label='Train')
        axes[0, 1].plot(self.history.history['val_loss'], label='Val')
        axes[0, 1].set_title('Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Precision
        axes[1, 0].plot(self.history.history['precision'], label='Train')
        axes[1, 0].plot(self.history.history['val_precision'], label='Val')
        axes[1, 0].set_title('Precision')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Recall
        axes[1, 1].plot(self.history.history['recall'], label='Train')
        axes[1, 1].plot(self.history.history['val_recall'], label='Val')
        axes[1, 1].set_title('Recall')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(config.MODEL_DIR, 'cnn_training_history.png'))
        plt.close()
        
    def evaluate(self, val_gen):
        """Evaluate model"""
        print("\n[*] Evaluating model...")
        
        # Get predictions
        predictions = self.model.predict(val_gen, verbose=1)
        y_pred = (predictions > 0.5).astype(int).flatten()
        y_true = val_gen.classes
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred, 
                                   target_names=['Normal', 'Stroke']))
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Normal', 'Stroke'],
                   yticklabels=['Normal', 'Stroke'])
        plt.title('Confusion Matrix - Improved CNN')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig(os.path.join(config.MODEL_DIR, 'cnn_confusion_matrix.png'))
        plt.close()
        
        print(f"\nConfusion Matrix:")
        print(f"  True Negatives:  {cm[0][0]}")
        print(f"  False Positives: {cm[0][1]}")
        print(f"  False Negatives: {cm[1][0]}")
        print(f"  True Positives:  {cm[1][1]}")


def main():
    print("="*80)
    print("IMPROVED CNN TRAINING WITH BALANCED CLASSES")
    print("="*80)
    
    cnn = ImprovedStrokeCNN()
    
    print("\n[1/5] Building model...")
    cnn.build_model()
    cnn.model.summary()
    
    print("\n[2/5] Preparing balanced dataset...")
    train_gen, val_gen, class_weight = cnn.prepare_balanced_data()
    
    print("\n[3/5] Training model...")
    cnn.train(train_gen, val_gen, class_weight)
    
    print("\n[4/5] Plotting history...")
    cnn.plot_history()
    
    print("\n[5/5] Evaluating model...")
    cnn.evaluate(val_gen)
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE!")
    print("="*80)


if __name__ == "__main__":
    main()