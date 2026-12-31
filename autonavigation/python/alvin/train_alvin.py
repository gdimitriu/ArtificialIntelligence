"""Train the RBFLayer from custom_gradient.py on .bmp images.

File names start with the direction: f = front, l = left, r = right
(e.g. f01.bmp, l01.bmp, r01.bmp).

Split: 50% train, 20% validation, 30% test (stratified per class).

Usage:
    python train_rbf.py <directory> [--epochs 50] [--centers 64]
"""
import argparse
import os

import numpy as np
from PIL import Image
import keras

from keras import ops

from custom_gradient import RBFLayer
from hybrid import ClassicRBFNetwork
from original import build_alvinn, gaussian_targets, decode_steering

CLASSES = {"f": 0, "l": 1, "r": 2}
CLASS_NAMES = ["front", "left", "right"]
IMG_H, IMG_W = 30, 32  # matches the 30*32 input in custom_gradient.py


def load_dataset(directory):
    xs, ys, names = [], [], []
    for fn in sorted(os.listdir(directory)):
        if not fn.lower().endswith(".bmp"):
            continue
        label = CLASSES.get(fn[0].lower())
        if label is None:
            print(f"Skipping {fn}: name must start with f, l or r")
            continue
        img = Image.open(os.path.join(directory, fn)).convert("L")
        img = img.resize((IMG_W, IMG_H))
        xs.append(np.asarray(img, dtype="float32").reshape(-1) / 255.0)
        ys.append(label)
        names.append(fn)
    if not xs:
        raise SystemExit(f"No usable .bmp files found in {directory}")
    return np.stack(xs), np.array(ys, dtype="int32"), names


def split_indices(y, rng, train=0.5, val=0.2):
    """Stratified 50/20/30 split; returns index arrays."""
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        n = len(idx)
        n_tr = int(round(n * train))
        n_va = int(round(n * val))
        tr += list(idx[:n_tr])
        va += list(idx[n_tr:n_tr + n_va])
        te += list(idx[n_tr + n_va:])
    return (rng.permutation(tr), rng.permutation(va), rng.permutation(te))


def train_gradient(x, y, tr, va, args, rng):
    """RBFLayer (custom gradient) + softmax Dense, trained with Adam."""
    model = keras.Sequential([
        keras.layers.Input(shape=(IMG_H * IMG_W,)),
        RBFLayer(num_centers=args.centers),
        keras.layers.Dense(len(CLASSES), activation="softmax"),
    ])
    # Initialise RBF centers from training images and sigma from the typical
    # distance between them; random_normal centers + sigma=1 give exp(-huge)=0
    # for 960-dim inputs, which makes the layer output zeros (loss stuck at ln 3).
    xt = x[tr]
    pick = rng.choice(len(xt), size=args.centers, replace=len(xt) < args.centers)
    centers = xt[pick] + rng.normal(0, 0.01, (args.centers, xt.shape[1])).astype("float32")
    d = np.sqrt(((xt[:, None, :] - xt[None, :, :]) ** 2).sum(-1))
    sigma = float(np.median(d[d > 0]))
    rbf = model.layers[0]
    rbf.centers.assign(centers)
    rbf.sigmas.assign(np.full((args.centers,), sigma, dtype="float32"))
    if args.seeds == 1:
        print(f"RBF init: sigma={sigma:.3f}")

    model.compile(optimizer=keras.optimizers.Adam(1e-2),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    fit_kwargs = {}
    if len(va):
        fit_kwargs["validation_data"] = (x[va], y[va])
    model.fit(x[tr], y[tr], epochs=args.epochs,
              batch_size=args.batch, verbose=2 if args.seeds == 1 else 0, **fit_kwargs)
    return lambda xs: model.predict(xs, verbose=0)


def train_hybrid(x, y, tr, args):
    """ClassicRBFNetwork from hybrid.py: K-means centers + pseudo-inverse
    output weights (no epochs). Targets are one-hot class vectors."""
    n_centers = min(args.centers, len(tr))  # K-means needs centers <= samples
    net = ClassicRBFNetwork(num_centers=n_centers, output_dim=len(CLASSES))
    onehot = np.eye(len(CLASSES), dtype="float32")[y[tr]]
    net.fit_hybrid(x[tr], onehot)
    return lambda xs: ops.convert_to_numpy(net(xs))


def train_original(x, y, tr, va, args, seed):
    """Original 1989 ALVINN net (original.py): 960 -> 4 sigmoid -> 45 sigmoid
    steering units, Gaussian-bump targets, SGD + MSE."""
    keras.utils.set_random_seed(seed)
    model = build_alvinn(learning_rate=args.orig_lr)
    n = len(CLASSES)
    fit_kwargs = {}
    if len(va):
        fit_kwargs["validation_data"] = (x[va], gaussian_targets(y[va], n))
    model.fit(x[tr], gaussian_targets(y[tr], n), epochs=args.orig_epochs,
              batch_size=args.orig_batch, verbose=2 if args.seeds == 1 else 0, **fit_kwargs)

    def predict(xs):  # report() takes argmax, so return one-hot of decoded class
        cls = decode_steering(model.predict(xs, verbose=0), n)
        return np.eye(n)[cls]
    return predict


def report(name, predict, x, y, idx, names, verbose=True):
    """Print accuracy (and per-file predictions if verbose); return accuracy."""
    if not len(idx):
        if verbose:
            print(f"[{name}] set is empty (too few images).")
        return float("nan")
    pred = np.argmax(predict(x[idx]), axis=1)
    acc = float(np.mean(pred == y[idx]))
    if verbose:
        print(f"[{name}] accuracy {acc:.4f}")
        for i, p_ in zip(idx, pred):
            print(f"  {names[i]}: true={CLASS_NAMES[y[i]]} pred={CLASS_NAMES[p_]}")
    return acc


def run_once(x, y, names, args, seed):
    """One split + training run; returns {metric_name: accuracy}."""
    verbose = args.seeds == 1
    rng = np.random.default_rng(seed)
    tr, va, te = split_indices(y, rng)
    print(f"seed {seed}: {len(x)} images -> train {len(tr)}, "
          f"validation {len(va)}, test {len(te)}")
    res = {}
    if args.model in ("rbf", "all"):
        predict = train_gradient(x, y, tr, va, args, rng)
        res["rbf test"] = report("rbf test", predict, x, y, te, names, verbose)
        res["rbf val"] = report("rbf val", predict, x, y, va, names, verbose)
    if args.model in ("hybrid", "all"):
        predict = train_hybrid(x, y, tr, args)
        res["hybrid test"] = report("hybrid test", predict, x, y, te, names, verbose)
        res["hybrid val"] = report("hybrid val", predict, x, y, va, names, verbose)
    if args.model in ("original", "all"):
        predict = train_original(x, y, tr, va, args, seed)
        res["original test"] = report("original test", predict, x, y, te, names, verbose)
        res["original val"] = report("original val", predict, x, y, va, names, verbose)
    if not verbose:
        print("  " +"  ".join(f"{k}={v:.3f}" for k, v in res.items()))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", help="directory containing the .bmp files")
    p.add_argument("--model", choices=["rbf", "hybrid", "original", "all"], default="all",
                   help="rbf = custom-gradient RBFLayer, hybrid = K-means + pseudo-inverse, original = 1989 ALVINN MLP")
    p.add_argument("--orig-batch", type=int, default=1,
                   help="batch size for the original ALVINN net (1 = online, as in 1989)")
    p.add_argument("--orig-lr", type=float, default=0.1,
                   help="SGD learning rate for the original ALVINN net")
    p.add_argument("--orig-epochs", type=int, default=500,
                   help="epochs for the original ALVINN net (plain SGD learns slowly)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--centers", type=int, default=64)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=42, help="first seed")
    p.add_argument("--seeds", type=int, default=1,
                   help="repeat with N different splits (seed, seed+1, ...) "
                        "and print mean/std/min/max accuracy")
    args = p.parse_args()
    if args.seeds < 1:
        raise SystemExit("--seeds must be >= 1")

    if not os.path.isdir(args.directory):
        raise SystemExit(f"Not a directory: {args.directory}")

    x, y, names = load_dataset(args.directory)
    all_res = [run_once(x, y, names, args, args.seed + k) for k in range(args.seeds)]

    if args.seeds > 1:
        print(f"\nSummary over {args.seeds} seeds "
              f"({args.seed}..{args.seed + args.seeds - 1}):")
        for key in all_res[0]:
            v = np.array([r[key] for r in all_res])
            print(f"  {key:12s} mean={np.nanmean(v):.3f}  std={np.nanstd(v):.3f}  "
                  f"min={np.nanmin(v):.3f}  max={np.nanmax(v):.3f}")


if __name__ == "__main__":
    main()
