import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
from src.config import Config
import time

# Завантаження моделі (кешуємо, щоб не вантажити щоразу)
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(Config.MODEL_PATH)

def preprocess_image(image):
    """
    Адаптація довільного зображення під формат моделі (28x28 grayscale)
    """
    # Конвертуємо в grayscale
    img_array = np.array(image.convert('L'))
    
    # Ресайз до 28x28
    img_resized = cv2.resize(img_array, (Config.IMG_WIDTH, Config.IMG_HEIGHT))
    
    # Інверсія кольорів (якщо фон білий, а об'єкт чорний - Fashion MNIST навпаки: фон чорний)
    # Це проста евристика: якщо середній колір світлий (>127), робимо інверсію
    if np.mean(img_resized) > 127:
        img_resized = 255 - img_resized
        
    # Нормалізація та решейп
    img_normalized = img_resized.astype('float32') / 255.0
    img_reshaped = img_normalized.reshape(1, Config.IMG_HEIGHT, Config.IMG_WIDTH, Config.CHANNELS)
    
    return img_reshaped, img_resized

# --- UI ---
st.title("👕 AI Fashion Classifier")
st.write("Система класифікації одягу на базі CNN. Завантажте зображення для аналізу.")

uploaded_file = st.file_uploader("Виберіть зображення...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    try:
        # Відображення оригіналу
        image = Image.open(uploaded_file)
        st.image(image, caption='Завантажене зображення', use_column_width=True)
        
        if st.button('Класифікувати'):
            with st.spinner('Обробка...'):
                model = load_model()
                
                # Обробка
                processed_img, debug_view = preprocess_image(image)
                
                # Інференс + Замір часу
                start = time.time()
                predictions = model.predict(processed_img)
                end = time.time()
                
                # Результати
                class_idx = np.argmax(predictions)
                class_name = Config.CLASS_NAMES[class_idx]
                confidence = np.max(predictions) * 100
                
                # Вивід
                st.success(f"Результат: **{class_name}**")
                st.info(f"Впевненість: {confidence:.2f}% | Час обробки: {end-start:.4f} сек")
                
                # Показати, що бачить нейромережа
                st.write("Що бачить нейромережа (після препроцесингу):")
                st.image(debug_view, width=100, clamp=True)
                
                # Графік ймовірностей
                st.bar_chart({Config.CLASS_NAMES[i]: float(predictions[0][i]) for i in range(10)})
                
    except Exception as e:
        st.error(f"Помилка при обробці: {e}")
        st.write("Переконайтеся, що файл models/fashion_cnn_v1.keras існує.")