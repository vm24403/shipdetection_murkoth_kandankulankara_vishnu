import customtkinter as ctk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.models import load_model
import cv2

# Load your trained model
model = load_model("ship_model.h5")  # Change this if your model is named differently
target_size = (80, 80)  # Match with your model's input shape

# GUI setup
ctk.set_appearance_mode("System")
ctk.set_default_color_theme("blue")
app = ctk.CTk()
app.geometry("500x600")
app.title("Ship Detection GUI")

# Label
label = ctk.CTkLabel(app, text="Select an image to check for ship", font=("Arial", 16))
label.pack(pady=20)

# Image display label
img_label = ctk.CTkLabel(app, text="")
img_label.pack()

# Result label
result_label = ctk.CTkLabel(app, text="", font=("Arial", 18, "bold"))
result_label.pack(pady=20)

# Prediction function
def predict_image(path):
    img = cv2.imread(path)
    img = cv2.resize(img, target_size)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)[0]
    class_idx = np.argmax(prediction)
    return "Ship" if class_idx == 1 else "No Ship"

# File picker + image loader
def select_image():
    file_path = filedialog.askopenfilename()
    if file_path:
        # Show image in GUI
        img = Image.open(file_path).resize((250, 250))
        img = ImageTk.PhotoImage(img)
        img_label.configure(image=img)
        img_label.image = img

        # Show result
        result = predict_image(file_path)
        result_label.configure(text=f"Prediction: {result}")

# Button
btn = ctk.CTkButton(app, text="Select Image", command=select_image)
btn.pack(pady=30)

app.mainloop()
