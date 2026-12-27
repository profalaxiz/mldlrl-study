import numpy as np
import matplotlib.pyplot as plt

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "1"

import tensorflow as tf
from tensorflow.keras.layers import Dense
from tensorflow.keras import Sequential

from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split

tf.keras.utils.set_random_seed(42)


# explicit way of carrying out forward prop one layer at a time
x = np.array([[200.0, 17.0]], dtype=np.float32)

layer1 = Dense(units=3, activation="sigmoid")
a1 = layer1(x)

layer2 = Dense(units=1, activation="sigmoid")
a2 = layer2(a1)

print(f"layer 1 output: {a1.numpy()}")
print(f"layer 2 output: {a2.numpy()}")

# same layers using Sequential, reusing the same weights
model = Sequential([layer1, layer2])
print(f"same output: {np.allclose(model(x).numpy(), a2.numpy())}")


# linear model - neuron without a nonlinear activation
X_train = np.array([[1.0], [2.0]], dtype=np.float32)
Y_train = np.array([[300.0], [500.0]], dtype=np.float32)

# one neuron with linear function (w * x + b)
linear_layer = Dense(units=1, activation="linear")

# call the layer once so tensorflow initializes w, b
linear_layer(X_train)

w, b = linear_layer.get_weights()
print(f"initial w = {w}")
print(f"initial b = {b}")

# manually set parameters
set_w = np.array([[200]], dtype=np.float32)
set_b = np.array([100], dtype=np.float32)

linear_layer.set_weights([set_w, set_b])
print(f"new weights: {linear_layer.get_weights()}")

# prediction for x = 1
a1 = linear_layer(X_train[0].reshape(1, 1))
print(f"prediction for x = 1: {a1.numpy()}")

# prediction for all examples
predictions = linear_layer(X_train).numpy()

plt.figure()
plt.scatter(X_train[:, 0], Y_train[:, 0], c="b", label="target")
plt.plot(X_train[:, 0], predictions[:, 0], c="r", label="predictions")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()


# neuron with sigmoid activation
X_train2 = np.array([0., 1, 2, 3, 4, 5], dtype=np.float32).reshape(-1, 1)
Y_train2 = np.array([0, 0, 0, 1, 1, 1], dtype=np.float32).reshape(-1, 1)

pos = Y_train2[:, 0] == 1
neg = Y_train2[:, 0] == 0

model2 = Sequential([
    tf.keras.Input(shape=(1,)),
    Dense(units=1, activation="sigmoid", name="L1")
])

logistic_layer = model2.get_layer("L1")

set_w = np.array([[2]], dtype=np.float32)
set_b = np.array([-4.5], dtype=np.float32)

logistic_layer.set_weights([set_w, set_b])

w2, b2 = logistic_layer.get_weights()

print(f"w = {w2}, b = {b2}")
print(f"w: {w2.shape}, b: {b2.shape}")

predict1 = model2(np.array([[1.0]], dtype=np.float32)).numpy()
print(f"probability for x = 1: {predict1}")

# probability curve
x = np.linspace(0, 5, 100, dtype=np.float32).reshape(-1, 1)
plt.figure()
plt.scatter(X_train2[pos, 0], Y_train2[pos, 0], label="class 1")
plt.scatter(X_train2[neg, 0], Y_train2[neg, 0], label="class 0")
plt.plot(x[:, 0], model2(x).numpy()[:, 0], label="sigmoid")
plt.xlabel("X")
plt.ylabel("probability")
plt.legend()

# w and b were set manually in both examples, no training yet


# shapes of weights and activations in a neural network
X = np.random.randint(1, 10, (10, 4)).astype(np.float32)

model = Sequential([
    tf.keras.Input(shape=(4,)),
    Dense(15, activation="relu"),
    Dense(5, activation="relu"),
    Dense(1, activation="sigmoid")
])

a = X

for layer in model.layers:
    a = layer(a)

    print(f"\n{layer.name}")
    print(f"output shape: {a.shape}")
    print(f"weight shape: {layer.kernel.shape}")
    print(f"bias shape: {layer.bias.shape}")


# multiclass classification using a neural network
centers = [[-5, 2], [-2, -2], [1, 2], [5, -2]]

X3, y3 = make_blobs(
    n_samples=2000, centers=centers, cluster_std=1.0, random_state=30
)

X3 = X3.astype(np.float32)
y3 = y3.astype(np.int32)

X_train3, X_temp, y_train3, y_temp = train_test_split(
    X3, y3, test_size=0.4, random_state=42, stratify=y3
)
X_cv, X_test, y_cv, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print(f"training input shape: {X_train3.shape}")

softmx_model = Sequential([
    tf.keras.Input(shape=(2,)),
    Dense(25, activation="relu", name="L1"),
    Dense(15, activation="relu", name="L2"),
    Dense(4, activation="linear", name="Output")
])

"""
cross entropy loss numerical stability:

L(z) = C + log(sum(exp(z_i - C))) - z_target
C = max(z)

use linear activation in the output layer and from_logits=True
the loss function handles softmax internally

sparse: integer class labels (0, 1, 2, 3)
categorical cross entropy: one-hot encoded labels
"""

softmx_model.compile(
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    optimizer=tf.keras.optimizers.Adam(0.001),
    metrics=["accuracy"]
)

history = softmx_model.fit(
    X_train3, y_train3,
    validation_data=(X_cv, y_cv),
    epochs=10,
    batch_size=32
)

softmx_model.summary()

# show output and parameter shapes
a = X_test

for layer in softmx_model.layers:
    a = layer(a)
    print(f"{layer.name} - output shape: {a.shape}")
    print(f"weight shape: {layer.kernel.shape}")
    print(f"bias shape: {layer.bias.shape}")

# evaluate on unseen data
test_loss, test_acc = softmx_model.evaluate(X_test, y_test, verbose=0)

print(f"test loss: {test_loss:.3f}")
print(f"test accuracy: {test_acc:.3f}")

pds = softmx_model.predict(X_test, verbose=0)    # logits, not probabilities
print(f"two example output vectors:\n{pds[:2]}")
print(f"largest value: {np.max(pds)}, smallest value: {np.min(pds)}")

sm_pds = tf.nn.softmax(pds, axis=1).numpy()    # only when probabilities are needed
print(f"two example probability vectors:\n{sm_pds[:2]}")
print(f"sum of probabilities: {sm_pds[0].sum():.3f}")

# argmax(logits) and argmax(probabilities) give the same predicted class
print(f"same predictions: {np.array_equal(np.argmax(pds, axis=1), np.argmax(sm_pds, axis=1))}")

for i in range(5):
    print(f"{sm_pds[i]}, category: {np.argmax(pds[i])}, target: {y_test[i]}")


# training and validation loss
plt.figure()
epochs = np.arange(1, len(history.history["loss"]) + 1)
plt.plot(epochs, history.history["loss"], label="training loss")
plt.plot(epochs, history.history["val_loss"], label="validation loss")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.legend()

plt.show()


"""
short summary:

regression:
    linear output + MeanSquaredError()

binary classification:
    sigmoid output + BinaryCrossentropy()
    or linear output + BinaryCrossentropy(from_logits=True)

multiclass classification:
    softmax output + SparseCategoricalCrossentropy()
    or linear output + SparseCategoricalCrossentropy(from_logits=True)

Adam and SGD are available in tf.keras.optimizers
"""
