"""Train the leaf-disease CNN.

Usage
    python train.py --name cnn_plain                 # standard augmentation
    python train.py --name cnn_bgswap --bgswap       # + background swap (leaves moved onto fields)
    python train.py --name mobilenet --model mobilenetv2 --bgswap   # needs internet for ImageNet weights
Model selection: best epoch on a validation set of lab photos + field-style composites (training
palettes, fixed seed). The field TEST palettes are never used for training or selection.
"""
import argparse
import json
import os
import time

import numpy as np
from tensorflow import keras

import backgrounds as bgm
import cnn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", choices=["small", "mobilenetv2"], default="small")
    ap.add_argument("--bgswap", action="store_true")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seed", type=int, default=381)
    args = ap.parse_args()
    keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    d = np.load("data/dataset.npz")
    X, M, y, sp = d["X"], d["M"], d["y"], d["split"]
    tr, va = sp == "train", sp == "val"
    vrng = np.random.default_rng(7)
    Xv_field = np.stack([bgm.composite(vrng, x, m, test=False) for x, m in zip(X[va], M[va])])
    Xv = cnn.to_input(np.concatenate([X[va], Xv_field]))
    yv = np.concatenate([y[va], y[va]])
    model = cnn.small_cnn(6) if args.model == "small" else cnn.mobilenet(6)
    model.compile(optimizer=keras.optimizers.Adam(2e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    best, best_w, hist = -1, None, []
    lr = 2e-3
    wait = 0
    for ep in range(args.epochs):
        t0 = time.time()
        Xe = cnn.bgswap_epoch(X[tr], M[tr], rng) if args.bgswap else X[tr]
        h = model.fit(cnn.to_input(Xe), y[tr], batch_size=64, epochs=1, verbose=0, shuffle=True)
        vl, vacc = model.evaluate(Xv, yv, batch_size=256, verbose=0)
        n = len(yv) // 2
        lab_acc = float((model.predict(Xv[:n], batch_size=256, verbose=0).argmax(1) == yv[:n]).mean())
        hist.append(dict(epoch=ep + 1, loss=float(h.history["loss"][0]), acc=float(h.history["accuracy"][0]),
                         val_loss=float(vl), val_acc=float(vacc)))
        if vacc > best:
            best, best_w, wait = vacc, model.get_weights(), 0
        else:
            wait += 1
            if wait == 3:                                       # reduce LR on plateau
                lr /= 3
                model.optimizer.learning_rate.assign(lr)
                wait = 0
        print(f"epoch {ep + 1:2d}  loss {hist[-1]['loss']:.3f}  acc {hist[-1]['acc']:.3f}  "
              f"val acc {vacc:.3f} (lab {lab_acc:.3f})  lr {lr:.1e}  {time.time() - t0:.0f}s", flush=True)
    model.set_weights(best_w)
    os.makedirs("models", exist_ok=True)
    model.save(f"models/{args.name}.keras")
    json.dump(dict(args=vars(args), best_val_acc=best, history=hist), open(f"models/{args.name}.json", "w"), indent=1)
    print(f"saved models/{args.name}.keras (best val acc {best:.3f})")


if __name__ == "__main__":
    main()
