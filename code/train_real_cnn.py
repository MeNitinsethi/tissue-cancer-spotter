#!/usr/bin/env python3
"""Tissue Cancer Spotter — REAL data CNN training (local, original code).

PathMNIST (MedMNIST, CC BY 4.0), binary: adenocarcinoma epithelium (8)
vs normal colon mucosa (6). Dataset read from /tmp, never redistributed.
Original small CNN in pure NumPy (im2col): conv24 -> pool -> conv48 ->
pool -> fc128 -> logit. Educational demo — not for diagnosis.
"""
import json, os, time
import numpy as np
from train_real import load_binary, metrics, auc  # reuse honest metric code

ROOT = os.path.dirname(os.path.abspath(__file__))
SEED, EPOCHS, BATCH, LR, WD = 42, 8, 256, 1e-3, 1e-4


def im2col(x, kh=3, kw=3):
    n, h, w, c = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    s = xp.strides
    cols = np.lib.stride_tricks.as_strided(
        xp, shape=(n, h, w, kh, kw, c),
        strides=(s[0], s[1], s[2], s[1], s[2], s[3]))
    return cols.reshape(n * h * w, kh * kw * c)


def col2im(dcols, shape):
    n, h, w, c = shape
    d = dcols.reshape(n, h, w, 3, 3, c)
    dxp = np.zeros((n, h + 2, w + 2, c), dtype=np.float32)
    for i in range(3):
        for j in range(3):
            dxp[:, i:i + h, j:j + w, :] += d[:, :, :, i, j, :]
    return dxp[:, 1:-1, 1:-1, :]


def conv_fwd(x, W, b):
    n, h, w, _ = x.shape
    cols = im2col(x)
    out = cols @ W.reshape(-1, W.shape[-1]) + b
    return out.reshape(n, h, w, W.shape[-1]), cols


def pool_fwd(x):
    n, h, w, c = x.shape
    xr = x.reshape(n, h // 2, 2, w // 2, 2, c)
    out = xr.max(axis=(2, 4))
    mask = (xr == out[:, :, None, :, None, :])
    return out, mask


def pool_bwd(dout, mask, shape):
    n, h, w, c = shape
    dxr = mask * dout[:, :, None, :, None, :]
    # split ties evenly
    cnt = mask.sum(axis=(2, 4), keepdims=True)
    dxr = dxr / np.maximum(cnt, 1)
    return dxr.reshape(shape)


class CNN:
    def __init__(self, rng):
        g = lambda *s: (rng.standard_normal(s) * np.sqrt(2 / np.prod(s[:-1]))).astype(np.float32)
        self.p = [g(3, 3, 3, 16), np.zeros(16, np.float32),
                   g(3, 3, 16, 32), np.zeros(32, np.float32),
                   g(7 * 7 * 32, 96), np.zeros(96, np.float32),
                   g(96, 1), np.zeros(1, np.float32)]

    def forward(self, x, train=False, rng=None):
        W1, b1, W2, b2, W3, b3, W4, b4 = self.p
        a1, cols1 = conv_fwd(x, W1, b1); r1 = np.maximum(a1, 0)
        s1, mask1 = pool_fwd(r1)
        a2, cols2 = conv_fwd(s1, W2, b2); r2 = np.maximum(a2, 0)
        s2, mask2 = pool_fwd(r2)
        flat = s2.reshape(len(x), -1)
        h = np.maximum(flat @ W3 + b3, 0)
        drop = None
        if train:
            drop = (rng.random(h.shape) > 0.3).astype(np.float32) / 0.7
            h = h * drop
        logit = (h @ W4 + b4).flatten()
        cache = (x.shape, cols1, a1, mask1, s1.shape, cols2, a2, mask2,
                 s2.shape, flat, h, drop)
        return logit, cache

    def backward(self, dlogit, cache):
        (xshape, cols1, a1, mask1, s1shape, cols2, a2, mask2,
         s2shape, flat, h, drop) = cache
        W1, b1, W2, b2, W3, b3, W4, b4 = self.p
        dl = dlogit.reshape(-1, 1).astype(np.float32)
        dW4 = h.T @ dl + WD * W4; db4 = dl.sum(0)
        dh = dl @ W4.T
        if drop is not None:
            dh = dh * drop
        dh_pre = dh * (h > 0) if drop is None else dh * ((h / np.maximum(drop, 1e-9)) > 0)
        dW3 = flat.T @ dh_pre + WD * W3; db3 = dh_pre.sum(0)
        ds2 = (dh_pre @ W3.T).reshape(s2shape)
        dr2 = pool_bwd(ds2, mask2, a2.shape)
        da2 = dr2 * (a2 > 0)
        n, hh, ww, f2 = da2.shape
        dW2 = (cols2.T @ da2.reshape(-1, f2)).reshape(W2.shape) + WD * W2
        db2 = da2.sum(axis=(0, 1, 2))
        ds1 = col2im(da2.reshape(-1, f2) @ W2.reshape(-1, f2).T, s1shape)
        dr1 = pool_bwd(ds1, mask1, a1.shape)
        da1 = dr1 * (a1 > 0)
        n, hh, ww, f1 = da1.shape
        dW1 = (cols1.T @ da1.reshape(-1, f1)).reshape(W1.shape) + WD * W1
        db1 = da1.sum(axis=(0, 1, 2))
        return [dW1, db1, dW2, db2, dW3, db3, dW4, db4]


def prep(xb, mean, std):
    return ((xb.astype(np.float32) / 255.0) - mean) / std


def predict(net, x, mean, std):
    probs = []
    for i in range(0, len(x), 512):
        logit, _ = net.forward(prep(x[i:i + 512], mean, std))
        probs.append(1 / (1 + np.exp(-logit)))
    return np.concatenate(probs)


def main():
    t0 = time.time(); rng = np.random.default_rng(SEED)
    xtr, ytr = load_binary("train"); xva, yva = load_binary("val"); xte, yte = load_binary("test")
    print(f"train {len(ytr)} val {len(yva)} test {len(yte)}", flush=True)
    mean = xtr.reshape(-1, 3).mean(0) / 255.0
    std = xtr.reshape(-1, 3).std(0) / 255.0
    mean = mean.astype(np.float32); std = std.astype(np.float32)
    net = CNN(rng)
    m = [np.zeros_like(p) for p in net.p]; v = [np.zeros_like(p) for p in net.p]
    step = 0; history = []
    for epoch in range(EPOCHS):
        idx = rng.permutation(len(ytr))
        for i in range(0, len(ytr), BATCH):
            j = idx[i:i + BATCH]
            xb = xtr[j].astype(np.float32)
            fh = rng.random(len(j)) < 0.5; xb[fh] = xb[fh][:, :, ::-1, :]
            fv = rng.random(len(j)) < 0.5; xb[fv] = xb[fv][:, ::-1, :, :]
            tr = rng.random(len(j)) < 0.5
            xb[tr] = np.transpose(xb[tr], (0, 2, 1, 3))
            xb *= rng.uniform(0.9, 1.1, size=(len(j), 1, 1, 3)).astype(np.float32)
            x = prep(np.clip(xb, 0, 255), mean, std)
            logit, cache = net.forward(x, train=True, rng=rng)
            p = 1 / (1 + np.exp(-logit))
            grads = net.backward((p - ytr[j]) / len(j), cache)
            step += 1
            for k in range(len(net.p)):
                m[k] = 0.9 * m[k] + 0.1 * grads[k]
                v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
                mh = m[k] / (1 - 0.9 ** step); vh = v[k] / (1 - 0.999 ** step)
                net.p[k] -= (LR * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
        mv = metrics(yva, predict(net, xva, mean, std))
        history.append({"epoch": epoch + 1, "val_accuracy": mv["accuracy"], "val_auc": mv["auc"]})
        print(f"epoch {epoch+1}/{EPOCHS} val acc {mv['accuracy']:.4f} auc {mv['auc']:.4f} ({time.time()-t0:.0f}s)", flush=True)

    pte = predict(net, xte, mean, std)
    result = {
        "task": "PathMNIST binary: colorectal adenocarcinoma epithelium (8) vs normal colon mucosa (6)",
        "data_source": "PathMNIST / MedMNIST, CC BY 4.0, via Zenodo record 5208230; dataset not redistributed",
        "model": f"original NumPy CNN conv16-pool-conv32-pool-fc96, {EPOCHS} epochs, flip/transpose/colour augmentation, seed {SEED}",
        "train_n": int(len(ytr)), "val": metrics(yva, predict(net, xva, mean, std)),
        "test": metrics(yte, pte), "history": history,
        "disclaimer": "Educational demo — not for diagnosis. 28x28 research patches, single dataset, no clinical validation.",
        "train_seconds": round(time.time() - t0, 1),
    }
    json.dump(result, open(f"{ROOT}/demo/metrics_real.json", "w"), indent=2)
    np.savez_compressed(f"{ROOT}/model_real.npz",
                        **{f"p{k}": net.p[k] for k in range(len(net.p))},
                        mean=mean, std=std)
    np.savez_compressed("/tmp/pathmnist_test_probs.npz", probs=pte, y=yte)
    print(json.dumps(result["test"], indent=2)); print("saved metrics + model")


if __name__ == "__main__":
    main()
