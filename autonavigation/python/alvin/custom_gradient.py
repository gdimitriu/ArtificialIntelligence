import keras
from keras import ops

@ops.custom_gradient
def gaussian_rbf(dist_sq, sigma):
    # Forward pass: exp(-r^2 / (2 * sigma^2))
    denom = 2.0 * ops.square(sigma) + 1e-8
    y = ops.exp(-dist_sq / denom)

    def grad(*args, upstream=None):
        if upstream is None:
            (upstream,) = args
        # Derivata analitică exactă a funcției Gaussiene
        d_dist_sq = upstream * (-y / denom)
        d_sigma = upstream * (y * dist_sq / (ops.power(sigma, 3) + 1e-8))
        # sigma has shape (num_centers,), so sum out the batch dimension
        d_sigma = ops.sum(d_sigma, axis=0)
        return d_dist_sq, d_sigma

    return y, grad

class RBFLayer(keras.layers.Layer):
    def __init__(self, num_centers, **kwargs):
        super().__init__(**kwargs)
        self.num_centers = num_centers

    def build(self, input_shape):
        in_dim = input_shape[-1]
        self.centers = self.add_weight(
            shape=(self.num_centers, in_dim),
            initializer="random_normal",
            trainable=True,
            name="centers"
        )
        self.sigmas = self.add_weight(
            shape=(self.num_centers,),
            initializer="ones",
            trainable=True,
            name="sigmas"
        )

    def call(self, inputs):
        # Calculul distanței euclidiene la pătrat: ||x - c_j||^2
        diff = ops.expand_dims(inputs, axis=1) - ops.expand_dims(self.centers, axis=0)
        dist_sq = ops.sum(ops.square(diff), axis=-1)
        return gaussian_rbf(dist_sq, self.sigmas)

if __name__ == "__main__":
    # Exemplu de arhitectură completă (Intrare imagine -> RBF -> Unghi direcție)
    model = keras.Sequential([
        keras.layers.Input(shape=(30 * 32,)), # Ex: imagine 30x32 aplatizată
        RBFLayer(num_centers=64),             # Stratul ascuns cu funcții radiale
        keras.layers.Dense(1)                 # Ieșirea: unghiul de bracaj al volanului
    ])
