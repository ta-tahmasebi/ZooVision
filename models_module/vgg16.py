from tensorflow.keras import applications, optimizers
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.models import Model

from config import IMG_SIZE, NUM_CLASSES


def build_model():
    base_model = applications.VGG16(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    base_model.trainable = False

    x = Flatten()(base_model.output)
    x = Dense(256, activation="relu")(x)
    output = Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=output)

    model.compile(
        optimizer=optimizers.SGD(learning_rate=1e-4, momentum=0.9),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model
