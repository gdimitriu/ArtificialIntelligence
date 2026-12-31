import numpy as np
import keras
from keras import ops
from sklearn.cluster import KMeans

class ClassicRBFLayer(keras.layers.Layer):
    def __init__(self, num_centers, **kwargs):
        super().__init__(**kwargs)
        self.num_centers = num_centers

    def build(self, input_shape):
        in_dim = input_shape[-1]
        # Parametrii sunt neantrenabili prin gradient (trainable=False)
        self.centers = self.add_weight(
            shape=(self.num_centers, in_dim),
            initializer="zeros",
            trainable=False,
            name="centers"
        )
        self.sigmas = self.add_weight(
            shape=(self.num_centers,),
            initializer="ones",
            trainable=False,
            name="sigmas"
        )

    def call(self, inputs):
        # Calculul distanței euclidiene la pătrat: ||x - c_j||^2
        diff = ops.expand_dims(inputs, axis=1) - ops.expand_dims(self.centers, axis=0)
        dist_sq = ops.sum(ops.square(diff), axis=-1)
        # Funcția Gaussiană: exp(-r^2 / (2 * sigma^2))
        return ops.exp(-dist_sq / (2.0 * ops.square(self.sigmas) + 1e-8))

class ClassicRBFNetwork(keras.Model):
    def __init__(self, num_centers, output_dim=1):
        super().__init__()
        self.rbf = ClassicRBFLayer(num_centers)
        # Stratul de ieșire liniar (fără funcție de activare)
        self.out_layer = keras.layers.Dense(output_dim, trainable=False)

    def call(self, inputs):
        phi = self.rbf(inputs)
        return self.out_layer(phi)

    def fit_hybrid(self, X_train, y_train):
        """
        Antrenarea clasică în 2 etape (fără backpropagation):
        Etapa 1: K-means pentru centre și formula distanței maxime pentru sigma.
        Etapa 2: Pseudoinversa Moore-Penrose pentru ponderile W.
        """
        # --- ETAPA 1: Determinarea nesupervizată a centrelor și dispersiilor ---
        kmeans = KMeans(n_clusters=self.rbf.num_centers, n_init=10, random_state=42)
        kmeans.fit(X_train)
        centers = kmeans.cluster_centers_

        # Calculul dispersiei sigma (formula clasică: d_max / sqrt(2 * M))
        # unde d_max este distanța maximă dintre oricare două centre
        dists = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
        d_max = np.max(dists)
        sigma_val = d_max / np.sqrt(2.0 * self.rbf.num_centers)
        sigmas = np.full((self.rbf.num_centers,), sigma_val, dtype="float32")

        # Construim stratul și încărcăm centrele și dispersiile
        self.rbf.build(X_train.shape)
        self.rbf.centers.assign(centers.astype("float32"))
        self.rbf.sigmas.assign(sigmas)

        # --- ETAPA 2: Calculul analitic al ponderilor (Pseudoinversa) ---
        # Calculăm matricea activărilor Phi pentru toate datele de intrare
        Phi = ops.convert_to_numpy(self.rbf(X_train))

        # Adăugăm o coloană de 1 pentru termenul liber (bias w_0)
        Phi_bias = np.hstack([Phi, np.ones((Phi.shape[0], 1), dtype="float32")])

        # Rezolvăm sistemul liniar Phi_bias * W = y_train prin pseudoinversă
        W_full = np.linalg.pinv(Phi_bias) @ y_train

        # Separăm ponderile W de bias și le încărcăm în stratul Dense
        weights = W_full[:-1, :]
        bias = W_full[-1, :]

        self.out_layer.build(Phi.shape)
        self.out_layer.set_weights([weights.astype("float32"), bias.astype("float32")])

def main():
    # --- Exemplu de testare (simulare problemă ALVINN: imagine -> unghi volan) ---
    X_dummy = np.random.rand(500, 960).astype("float32")      # 500 imagini 30x32
    y_dummy = np.random.uniform(-1, 1, (500, 1)).astype("float32") # unghi direcție

    rbf_net = ClassicRBFNetwork(num_centers=50, output_dim=1)
    rbf_net.fit_hybrid(X_dummy, y_dummy)  # Antrenare instantanee, fără epoci!

    predictie_unghi = rbf_net(X_dummy[:5])
    print("Unghiuri prezise:", ops.convert_to_numpy(predictie_unghi).flatten())


if __name__ == "__main__":
    main()
