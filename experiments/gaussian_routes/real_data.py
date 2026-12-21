"""Offline data preparation for the GBP site-reconstruction experiments.

load(name, data_root, fold=0) returns train, validation, test and JSON metadata.
Each matrix has one example per row and contiguous site blocks along axis 1.
data_root contains ic/mfeat.zip and branch/sarcos_inv{,_test}.mat.
No downloads, fitting across splits, or persistent caches.

Multiple Features: R. Duin (1998), UCI, https://doi.org/10.24432/C5HC70
(CC BY 4.0). Member hashes, view order and splits follow the project's
experiments/sheaf_robotics/previous/mfeat/run.py. Here each view is reduced to
three standardized training principal components, changing the target space.

SARCOS inverse dynamics: https://gaussianprocess.org/gpml/data/
(sarcos_inv.mat, sarcos_inv_test.mat). The input overlap exclusion follows
branchbase.robot. A separate validation tail is reserved before preprocessing.
Joint blocks include measured torque. Reconstructing a missing block from
other joints is a different task from predicting torque from kinematics alone.
"""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np


_VIEWS = {
    "fac": (216, "83be9bc9fd50c6dd0b0532f6b6101956f1cf51c71b33f22d3f0cd2b5befb31b5"),
    "fou": (76, "d2bed48a4d302efe77bd80d52e16a211e99efe6fee9baf1c28dcc199c43c50ad"),
    "kar": (64, "db832668544497d0c06a2c1d1bfa0e17ba672812b7cfa6ed19f0941e19e1d7fa"),
    "mor": (6, "8767b326d874f096de06d525a2df4e610f4e9dfe91e29c250d8a3054907e3b61"),
    "pix": (240, "70a1cd033add46614464a8740ddc23c3693765985bde52ccb6b702bff23b64f1"),
    "zer": (47, "d4a0e302f2f61e823b906f78818c7c0ef078c0bbc23022affd6607d60ecfe4f3"),
}
_SARCOS = {
    "sarcos_inv": (44484, "b8a249733253ba6097372fedee7696833fcf30de42037d5b4a7227f21a6d1d97"),
    "sarcos_inv_test": (4449, "161a59b5c3b4f4b404584323f181607b2acbe620eb134dc720760dc3f38f5cec"),
}


def _check(x, shape, label):
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"Invalid shape or nonfinite values in {label}")


def _standardize(x, n_train):
    mean = x[:n_train].mean(axis=0)
    scale = x[:n_train].std(axis=0)
    return (x - mean) / np.where(scale > 0, scale, 1.0)


def _mfeat(root, fold):
    if fold not in range(6):
        raise ValueError("mfeat fold must be 0 through 5")
    rng = np.random.default_rng(17413 + fold)
    tr, va, te = [], [], []
    for digit in range(10):
        rows = 200 * digit + rng.permutation(200)
        if fold == 0:
            tr.extend(rows[:120])
            va.extend(rows[120:160])
            te.extend(rows[160:])
        elif digit // 2 == fold - 1:
            te.extend(rows)
        else:
            tr.extend(rows[:150])
            va.extend(rows[150:])
    order = np.array(tr + va + te)
    if sorted(order) != list(range(2000)) or list(map(len, (tr, va, te))) != [1200, 400, 400]:
        raise ValueError("Invalid Multiple Features split")

    blocks, explained = [], {}
    with ZipFile(root / "ic" / "mfeat.zip") as archive:
        for view, (width, digest) in _VIEWS.items():
            raw = archive.read("mfeat-" + view)
            if sha256(raw).hexdigest() != digest:
                raise ValueError(f"Unexpected input digest for mfeat-{view}")
            x = np.loadtxt(BytesIO(raw), dtype=np.float64)
            _check(x, (2000, width), view)
            z = _standardize(x[order], len(tr))
            # Fit PCA on the standardized training descriptors only. Sign each
            # loading by its largest-magnitude entry for reproducible coordinates.
            _, singular, vt = np.linalg.svd(z[:len(tr)], full_matrices=False)
            if singular[2] <= np.finfo(float).eps * max(len(tr), width) * singular[0]:
                raise ValueError(f"Fewer than three independent components in {view}")
            axes = vt[:3].T.copy()
            axes *= np.sign(axes[np.argmax(np.abs(axes), axis=0), np.arange(3)])
            blocks.append(_standardize(z @ axes, len(tr)))
            explained[view] = float((singular[:3] ** 2).sum() / (singular ** 2).sum())
    meta = {
        "dims": [3] * len(_VIEWS),
        "sites": list(_VIEWS),
        "coordinates": ["pc1", "pc2", "pc3"],
        "split": "stratified" if fold == 0 else "two held-out digits",
        "held_out_digits": [] if fold == 0 else [2 * fold - 2, 2 * fold - 1],
        "seed": 17413 + fold,
        "train_explained_fraction": explained,
        "member_sha256": {k: v[1] for k, v in _VIEWS.items()},
    }
    return np.concatenate(blocks, axis=1), len(tr), len(va), meta


def _sarcos(root, fold):
    from scipy.io import loadmat

    if fold not in (0, 1):
        raise ValueError("sarcos fold must be 0 (official) or 1 (file-order stress test)")

    def read(key):
        rows, digest = _SARCOS[key]
        raw = (root / "branch" / (key + ".mat")).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unexpected input digest for {key}")
        x = np.asarray(loadmat(BytesIO(raw))[key], dtype=np.float64)
        _check(x, (rows, 28), key)
        return x

    train = read("sarcos_inv")
    if fold == 0:
        test = read("sarcos_inv_test")
    else:
        # File order is a sensitivity analysis, not a guarantee of time order.
        test = train[int(.8 * len(train)):]
        train = train[:int(.7 * len(train))]

    def exclude_inputs(pool, held):
        # Use only kinematic inputs for the exact-match exclusion, never torques.
        blocked = {tuple(row) for row in held[:, :21]}
        keep = np.fromiter((tuple(row) not in blocked for row in pool[:, :21]),
                           dtype=bool, count=len(pool))
        return pool[keep], int((~keep).sum())

    train, overlap = exclude_inputs(train, test)
    if fold == 0 and overlap != 4449:
        raise ValueError(f"Unexpected overlap with the official SARCOS test set: {overlap}")
    cut = int(.9 * len(train))
    valid = train[cut:]
    train, valid_overlap = exclude_inputs(train[:cut], valid)
    x = _standardize(np.vstack((train, valid, test)), len(train))
    # Input columns are grouped by physical quantity, then by joint.
    x = x.reshape(-1, 4, 7).transpose(0, 2, 1).reshape(-1, 28)
    meta = {
        "dims": [4] * 7,
        "sites": [f"joint{i}" for i in range(1, 8)],
        "coordinates": ["position", "velocity", "acceleration", "torque"],
        "split": "official" if fold == 0 else "first 70% vs last 20% of training file",
        "validation": "last 10% after excluding test inputs, rounding up",
        "removed_test_input_matches": overlap,
        "removed_validation_input_matches": valid_overlap,
        "file_sha256": {k: v[1] for k, v in _SARCOS.items() if fold == 0 or k == "sarcos_inv"},
    }
    return x, len(train), len(valid), meta


def load(name, data_root, fold=0):
    """Load a verified dataset and return (X_train, X_valid, X_test, metadata)."""
    if name not in ("mfeat", "sarcos"):
        raise ValueError("Expected dataset name 'mfeat' or 'sarcos'")
    if not isinstance(fold, (int, np.integer)):
        raise TypeError("fold must be an integer")
    fold = int(fold)
    prepare = _mfeat if name == "mfeat" else _sarcos
    x, n, v, meta = prepare(Path(data_root), fold)
    if min(n, v, len(x) - n - v) <= 0:
        raise ValueError("Empty data split")
    _check(x, (len(x), sum(meta["dims"])), name)
    meta.update(name=name, fold=fold, n_train=n, n_valid=v, n_test=len(x) - n - v,
                standardization="per coordinate, training mean and population std")
    return x[:n], x[n:n + v], x[n + v:], meta
