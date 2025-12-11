import os

class Config:
    # Параметри зображення
    IMG_HEIGHT = 28
    IMG_WIDTH = 28
    CHANNELS = 1
    NUM_CLASSES = 10
    
    # Класи Fashion MNIST
    CLASS_NAMES = [
        'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
        'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
    ]
    
    # Гіперпараметри навчання
    BATCH_SIZE = 64
    EPOCHS = 15
    LEARNING_RATE = 0.001
    
    # Шляхи
    MODEL_PATH = os.path.join('models', 'fashion_cnn_v1.keras')