def train_model(model, train_gen, val_gen, epochs=10, batch_size=32):
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        batch_size=batch_size
    )
    return history
