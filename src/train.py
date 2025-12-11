import os
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from src.data_loader import load_and_preprocess_data
from src.model import build_cnn_model
from src.config import Config

def train():
    # Завантаження даних
    (x_train, y_train), (x_val, y_val), _ = load_and_preprocess_data()

    # Створення моделі
    model = build_cnn_model()

    # Callbacks для оптимізації навчання
    os.makedirs('models', exist_ok=True)
    
    # Зберігаємо тільки найкращу модель
    checkpoint = ModelCheckpoint(Config.MODEL_PATH, monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')
    
    # Зупиняємо, якщо модель не вчиться
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    # Зменшуємо швидкість навчання, якщо вийшли на плато
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=0.00001)

    print("Початок навчання...")
    history = model.fit(
        x_train, y_train,
        epochs=Config.EPOCHS,
        batch_size=Config.BATCH_SIZE,
        validation_data=(x_val, y_val),
        callbacks=[checkpoint, early_stop, reduce_lr],
        verbose=1
    )

    # Візуалізація історії навчання
    plot_history(history)

def plot_history(history):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Train Accuracy')
    plt.plot(epochs_range, val_acc, label='Val Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Train Loss')
    plt.plot(epochs_range, val_loss, label='Val Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    
    plt.savefig('training_history.png')
    print("Графік навчання збережено як 'training_history.png'")

if __name__ == "__main__":
    train()