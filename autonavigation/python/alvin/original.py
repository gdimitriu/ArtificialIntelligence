"""The original ALVINN network (Pomerleau, 1989) in Keras.

Architecture from "ALVINN: An Autonomous Land Vehicle in a Neural Network":
  - input retina: 30 x 32 video image (960 units)  [the paper also has an
    8 x 32 laser range-finder retina and a road-intensity feedback unit;
    there is no such sensor data here, so only the video retina is used]
  - ONE hidden layer of just 4 sigmoid units, fully connected
  - 45 sigmoid output units representing the steering direction, from
    sharp left (unit 0) through straight ahead (middle) to sharp right
    (unit 44)
  - trained with plain back-propagation (gradient descent with momentum),
    mean-squared error
  - the training target is a Gaussian "bump" of activation centred on the
    correct steering unit; the steering command is read from the output
    unit with the highest activation.
"""
import numpy as np
import keras

IN_DIM = 30 * 32
HIDDEN = 4
N_OUT = 45
BUMP_SIGMA = 3.0  # width of the Gaussian target, in output units


def build_alvinn(learning_rate=0.1, momentum=0.9):
    model = keras.Sequential([
        keras.layers.Input(shape=(IN_DIM,)),
        keras.layers.Dense(HIDDEN, activation="sigmoid", name="hidden"),
        keras.layers.Dense(N_OUT, activation="sigmoid", name="steering"),
    ])
    model.compile(optimizer=keras.optimizers.SGD(learning_rate, momentum=momentum),
                  loss="mse")
    return model


def steering_positions(n_classes):
    """Output-unit index for each class, evenly spread over the 45 units.
    3 classes (left, front, right) -> units 7, 22, 37."""
    margin = N_OUT / (2.0 * n_classes)
    return np.linspace(margin, N_OUT - 1 - margin, n_classes)


def gaussian_targets(labels, n_classes, sigma=BUMP_SIGMA):
    """Class labels -> (n, 45) Gaussian bumps centred on the class's unit."""
    pos = steering_positions(n_classes)[labels]
    units = np.arange(N_OUT)[None, :]
    return np.exp(-((units - pos[:, None]) ** 2) / (2.0 * sigma ** 2)).astype("float32")


def decode_steering(outputs, n_classes):
    """(n, 45) activations -> class index, via the most active steering unit
    and the nearest class position."""
    peak = np.argmax(outputs, axis=1)
    pos = steering_positions(n_classes)
    return np.argmin(np.abs(peak[:, None] - pos[None, :]), axis=1)


def main():
    # Smoke test on random data: image -> steering unit
    x = np.random.rand(60, IN_DIM).astype("float32")
    y = np.random.randint(0, 3, 60)
    model = build_alvinn()
    model.summary()
    model.fit(x, gaussian_targets(y, 3), epochs=5, verbose=2)
    print("Predicted classes:", decode_steering(model.predict(x[:5], verbose=0), 3))


if __name__ == "__main__":
    main()
