"""Train the character CNN on normalised AHCD (writer-disjoint test set kept aside).

Usage:  python train.py [--epochs 30]
Validation: 10 % of the training images (random); the official test writers are never used.
"""
import argparse
import json
import os
import time

import numpy as np
from tensorflow import keras

import chars
import model as mdl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=381)
    args = ap.parse_args()
    keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if not os.path.exists("data/ahcd_norm.npz"):
        Xtr, ytr, Xte, yte = chars.load_ahcd()
        np.savez_compressed("data/ahcd_norm.npz", Xtr=chars.normalize_all(Xtr), ytr=ytr,
                            Xte=chars.normalize_all(Xte), yte=yte)
    d = np.load("data/ahcd_norm.npz")
    X, y = d["Xtr"], d["ytr"]
    idx = rng.permutation(len(y))
    va, tr = idx[:len(y) // 10], idx[len(y) // 10:]
    m = mdl.build()
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    best, best_w, hist, lr, wait = -1, None, [], 1e-3, 0
    for ep in range(args.epochs):
        t0 = time.time()
        h = m.fit(mdl.augment(X[tr], rng)[..., None], y[tr], batch_size=128, epochs=1, verbose=0, shuffle=True)
        _, vacc = m.evaluate(X[va][..., None], y[va], batch_size=512, verbose=0)
        hist.append(dict(epoch=ep + 1, loss=float(h.history["loss"][0]), acc=float(h.history["accuracy"][0]), val_acc=float(vacc)))
        if vacc > best:
            best, best_w, wait = vacc, m.get_weights(), 0
        else:
            wait += 1
            if wait == 3:
                lr /= 3
                m.optimizer.learning_rate.assign(lr)
                wait = 0
        print(f"epoch {ep + 1:2d}  loss {hist[-1]['loss']:.3f}  acc {hist[-1]['acc']:.3f}  val acc {vacc:.4f}  "
              f"lr {lr:.1e}  {time.time() - t0:.0f}s", flush=True)
    m.set_weights(best_w)
    os.makedirs("models", exist_ok=True)
    m.save("models/ahcd_cnn.keras")
    json.dump(dict(best_val_acc=best, history=hist), open("models/ahcd_cnn.json", "w"), indent=1)
    print(f"saved models/ahcd_cnn.keras (best val acc {best:.4f})")


if __name__ == "__main__":
    main()
