import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from task_and_baseline import baseline, build_task_helpers


CHALLENGE_URL = "https://drive.google.com/file/d/1BBHVSI4KB-B8OX46eN1Nm4ARCeq6Rui4/view?usp=sharing"
CHALLENGE_FILE = Path("challenge.mat")
RESULTS_FILE = Path("results.json")


def ensure_dataset(path: Path) -> None:
    """Download challenge.mat if it is missing."""
    if path.exists():
        return

    try:
        import gdown
    except ImportError as exc:
        raise RuntimeError(
            "challenge.mat not found and gdown is not installed. "
            "Install it with: pip install gdown"
        ) from exc

    print(f"Downloading dataset to {path} ...")
    ok = gdown.download(CHALLENGE_URL, str(path), quiet=False, fuzzy=True)
    if not ok or not path.exists():
        raise RuntimeError("Failed to download challenge.mat")


def load_data(path: Path):
    data = loadmat(path, simplify_cells=True)
    tx = data["tx"].astype(np.complex128)
    rx = data["rx"].astype(np.complex128)
    fs = float(data["Fs"])
    n_samples, _ = tx.shape
    return tx, rx, fs, n_samples


def normalize_tx(tx: np.ndarray) -> np.ndarray:
    denom = np.sqrt(np.mean(np.abs(tx) ** 2, axis=0, keepdims=True)) + 1e-30
    return tx / denom


def your_canceller(tx_n: np.ndarray, rx: np.ndarray, helpers: dict) -> np.ndarray:
    """
    Replace with your final method.
    Must return rx_hat with same shape as rx.
    """
    del tx_n
    fit_tx_prediction = helpers["fit_tx_prediction"]
    score_filter = helpers["score_filter"]
    score = helpers["score"]

    tx_pred = fit_tx_prediction(rx)
    best_rx_hat = rx - tx_pred
    best_avg = -np.inf

    yb = np.column_stack([score_filter(rx[:, ch]) for ch in range(rx.shape[1])])
    pb = np.column_stack([score_filter(tx_pred[:, ch]) for ch in range(rx.shape[1])])
    den = np.sum(np.abs(pb) ** 2, axis=0) + 1e-30
    a_ls = np.sum(np.conj(pb) * yb, axis=0) / den

    mags = np.clip(np.abs(a_ls), 0.7, 1.3)
    a_ls = mags * np.exp(1j * np.angle(a_ls))

    for mix in (0.0, 0.25, 0.5, 0.75, 1.0):
        a = (1.0 - mix) * np.ones_like(a_ls) + mix * a_ls
        candidate = rx - tx_pred * a[np.newaxis, :]
        _, avg = score(rx, candidate, label=f"tune_mix={mix:.2f}")
        if avg > best_avg:
            best_avg = avg
            best_rx_hat = candidate

    return best_rx_hat


def main() -> None:
    ensure_dataset(CHALLENGE_FILE)

    tx, rx, fs, n_samples = load_data(CHALLENGE_FILE)
    tx_n = normalize_tx(tx)
    helpers = build_task_helpers(tx_n, fs, n_samples)

    print("\n=== Baseline ===")
    baseline_reds, baseline_avg = helpers["score"](
        rx,
        baseline(tx_n, rx, helpers["fit_tx_prediction"]),
        label="baseline",
    )

    print("=== Your Solution ===")
    yours_reds, yours_avg = helpers["score"](
        rx,
        your_canceller(tx_n, rx, helpers),
        label="yours",
    )

    results = {
        "baseline": {
            "per_channel_db": baseline_reds,
            "average_db": baseline_avg,
        },
        "yours": {
            "per_channel_db": yours_reds,
            "average_db": yours_avg,
        },
    }

    with RESULTS_FILE.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Saved: {RESULTS_FILE.resolve()}")


if __name__ == "__main__":
    main()