import tensorflow as tf
from tensorflow.keras import layers, models
from src.config import Config

def build_cnn_model():
    """
    Будує згорткову нейронну мережу (CNN).
    """
    model = models.Sequential([
        # Виділення базових ознак
        layers.Conv2D(32, (3, 3), padding='same', input_shape=(Config.IMG_HEIGHT, Config.IMG_WIDTH, Config.CHANNELS)),
        layers.BatchNormalization(), 
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Виділення складніших ознак
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Глибокі ознаки
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),

        # Класифікатор
        layers.Flatten(),
        layers.Dense(128),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.5),
        layers.Dense(Config.NUM_CLASSES, activation='softmax') 
    ])

    # Компіляція
    optimizer = tf.keras.optimizers.Adam(learning_rate=Config.LEARNING_RATE)
    model.compile(optimizer=optimizer,
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model

if __name__ == "__main__":
    model = build_cnn_model()
    model.summary()