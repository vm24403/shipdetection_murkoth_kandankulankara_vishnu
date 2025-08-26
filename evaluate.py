def evaluate_model(model, val_gen):
    loss, acc = model.evaluate(val_gen)
    print(f"Validation Loss: {loss:.4f}")
    print(f"Validation Accuracy: {acc:.4f}")
