import time
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from src.data_loader import load_and_preprocess_data
from src.config import Config

def evaluate():
    if not os.path.exists(Config.MODEL_PATH):
        print("Модель не знайдена. Спочатку запустіть src/train.py")
        return

    # Завантаження даних та моделі
    _, _, (x_test, y_test) = load_and_preprocess_data()
    model = tf.keras.models.load_model(Config.MODEL_PATH)
    
    print("\n--- Оцінка на тестовому наборі ---")
    
    # 1. Замір часу інференсу
    start_time = time.time()
    single_sample = x_test[0:1] 
    _ = model.predict(single_sample, verbose=0)
    end_time = time.time()
    inference_time = end_time - start_time
    print(f"Час обробки одного зображення: {inference_time:.4f} сек (Вимога: < 0.5s)")

    # 2. Прогноз на всьому тесті
    y_pred_probs = model.predict(x_test)
    y_pred_classes = np.argmax(y_pred_probs, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)

    # 3. Метрики (Precision, Recall, F1)
    report = classification_report(y_true_classes, y_pred_classes, target_names=Config.CLASS_NAMES)
    print("\nClassification Report:\n")
    print(report)

    # Перевірка загальної точності
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test Accuracy: {accuracy * 100:.2f}%")
    
    if accuracy >= 0.90:
        print("✅ Успіх: Точність вище 90%")
    else:
        print("⚠️ Увага: Точність нижче 90%, спробуйте збільшити епохи або змінити архітектуру.")

if __name__ == "__main__":
    import os
    evaluate()