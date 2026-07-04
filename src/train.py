def train_model(model, X_train, y_train):
    from tensorflow.keras.optimizers import Adam
    optimizer = Adam(learning_rate=0.001)
    model.compile(loss='binary_crossentropy', optimizer=optimizer)
    model.fit(X_train, y_train, epochs=50)
