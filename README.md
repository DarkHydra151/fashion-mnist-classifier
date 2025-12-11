# Fashion Object Classification System

Система на основі згорткових нейронних мереж (CNN) для класифікації зображень одягу. Проєкт розроблено на Python 3.8+ з використанням TensorFlow/Keras.

## Функціонал
* Класифікація 10 типів одягу (T-shirt, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot).
* Точність моделі > 90%.
* Веб-інтерфейс для завантаження власних фото.
* Висока швидкість обробки (< 0.1 сек/зображення).

## Структура проєкту
* `src/model.py` - Архітектура CNN (Conv2D + BatchNormalization + Dropout).
* `src/train.py` - Навчання моделі з чекпоїнтами.
* `src/evaluate.py` - Розрахунок метрик (Precision, Recall, F1).
* `app.py` - Web-інтерфейс на Streamlit.

## Встановлення та запуск

### 1. Встановлення залежностей
```bash
pip install -r requirements.txt