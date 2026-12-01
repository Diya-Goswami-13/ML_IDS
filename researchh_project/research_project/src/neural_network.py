"""NN component. Documented deviation from the manuscript: scikit-learn MLPClassifier (ReLU, Adam, L2, early stopping on an
internal 10% split of the *fit* data) instead of PyTorch/Keras (no deep-learning framework available in the build sandbox) and
no dropout (not provided by sklearn). Architecture: 3 hidden layers (128,64,32)."""
from __future__ import annotations
from sklearn.neural_network import MLPClassifier

def build_mlp(seed: int = 0, hidden=(128, 64, 32), alpha: float = 1e-4, max_iter: int = 60) -> MLPClassifier:
    return MLPClassifier(hidden_layer_sizes=tuple(hidden), activation="relu", solver="adam", alpha=alpha, batch_size=256,
                         learning_rate_init=1e-3, max_iter=max_iter, early_stopping=True, validation_fraction=0.1,
                         n_iter_no_change=8, random_state=seed)
