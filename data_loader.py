import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def load_data(image_dir, target_size=(80, 80), batch_size=32):
    # ImageDataGenerator to load and preprocess images
    datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
    
    # Flow images from directories
    train_generator = datagen.flow_from_directory(
        image_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',  # Categorical labels (ship vs no ship)
        subset='training'  # Use 80% for training
    )
    
    validation_generator = datagen.flow_from_directory(
        image_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',  # Categorical labels (ship vs no ship)
        subset='validation'  # Use 20% for validation
    )
    
    return train_generator, validation_generator
