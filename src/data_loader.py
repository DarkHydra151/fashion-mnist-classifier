import tensorflow as tf
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.utils import to_categorical
from src.config import Config

def load_and_preprocess_data():
    """
    Завантажує датасет Fashion-MNIST, нормалізує та готує дані.
    """
    # 1. Завантаження
    (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

    # 2. Нормалізація 
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    # 3. Решейп під CNN 
    x_train = x_train.reshape((-1, Config.IMG_HEIGHT, Config.IMG_WIDTH, Config.CHANNELS))
    x_test = x_test.reshape((-1, Config.IMG_HEIGHT, Config.IMG_WIDTH, Config.CHANNELS))

    # 4. One-hot encoding для міток
    y_train = to_categorical(y_train, Config.NUM_CLASSES)
    y_test = to_categorical(y_test, Config.NUM_CLASSES)

    # 5. Створення валідаційного набору 
    val_split = int(len(x_train) * 0.1)
    x_val = x_train[:val_split]
    y_val = y_train[:val_split]
    x_train = x_train[val_split:]
    y_train = y_train[val_split:]

    print(f"Data Loaded: Train {x_train.shape}, Val {x_val.shape}, Test {x_test.shape}")
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)