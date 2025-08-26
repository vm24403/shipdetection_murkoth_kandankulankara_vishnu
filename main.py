from data_loader import load_data
from model import build_model
from train import train_model
from evaluate import evaluate_model
from utils import plot_history

def main():
    # Define the directory where images are stored
    image_dir = 'D:/ship/images'  # Update this to your actual directory path
    
    # Load the data using ImageDataGenerator
    train_gen, val_gen = load_data(image_dir)

    # Build the model
    model = build_model()

    # Train the model
    history = train_model(model, train_gen, val_gen)

    # Evaluate the model
    evaluate_model(model, val_gen)

    # Plot training history
    plot_history(history)

    # Save the trained model
    model.save("D:/ship/ship_model.h5") 

if __name__ == "__main__":
    main()
