"""
models.py – All neural‑network architectures for India AQI classification.

Contains:
    1. LIFLayer / SNN          – Baseline Leaky Integrate‑and‑Fire SNN
    2. ANN                      – Standard Multi‑Layer Perceptron (ReLU + Softmax)
    3. ConvertedSNN             – ANN→SNN conversion (weight‑normalised IF neurons)
    4. PLIFLayer / PLIFSNN      – Parametric LIF (learnable τ)
    5. ALIFLayer / ALIFSNN      – Adaptive LIF (dynamic threshold)
"""

import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def rate_encode(X, T):
    """Poisson rate‑coding: X ∈ [0,1]^(N,D) → spikes ∈ {0,1}^(T,N,D)."""
    return (np.random.rand(T, *X.shape) < X[None]).astype(np.float32)


def _softmax(logits):
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _adam_step(param, grad, state, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    """In‑place Adam update.  `state` = dict with keys m, v, t."""
    state["t"] += 1
    g = np.clip(grad, -1.0, 1.0).astype(np.float32)
    state["m"][:] = b1 * state["m"] + (1 - b1) * g
    state["v"][:] = b2 * state["v"] + (1 - b2) * g * g
    mh = state["m"] / (1 - b1 ** state["t"])
    vh = state["v"] / (1 - b2 ** state["t"])
    param -= (lr * mh / (np.sqrt(vh) + eps)).astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# 1.  Baseline SNN  (Leaky Integrate‑and‑Fire)
# ──────────────────────────────────────────────────────────────────────────────

class LIFLayer:
    """Leaky Integrate‑and‑Fire layer with surrogate gradient & Adam."""

    def __init__(self, n_in, n_out, tau_mem=20.0, threshold=0.5, lr=1e-3):
        self.W = (np.random.randn(n_in, n_out) * np.sqrt(2.0 / n_in)).astype(np.float32)
        self.b = np.zeros(n_out, dtype=np.float32)
        self.alpha = np.float32(np.exp(-1.0 / tau_mem))
        self.thr = np.float32(threshold)
        self.lr = lr
        # Adam state
        self.sW = {"m": np.zeros_like(self.W), "v": np.zeros_like(self.W), "t": 0}
        self.sb = {"m": np.zeros_like(self.b), "v": np.zeros_like(self.b), "t": 0}

    def forward(self, spk_in):
        T, B, _ = spk_in.shape
        n_out = self.W.shape[1]
        mem = np.zeros((B, n_out), dtype=np.float32)
        self._si = spk_in
        self._mh = np.empty((T, B, n_out), dtype=np.float32)
        self._sh = np.empty((T, B, n_out), dtype=np.float32)
        for t in range(T):
            mem = self.alpha * mem + spk_in[t] @ self.W + self.b
            spk = (mem >= self.thr).astype(np.float32)
            mem -= self.thr * spk
            self._mh[t] = mem
            self._sh[t] = spk
        return self._sh

    def backward(self, dout):
        T = dout.shape[0]
        dW = np.zeros_like(self.W)
        db = np.zeros_like(self.b)
        din = np.zeros_like(self._si)
        for t in range(T):
            sg = np.maximum(0.0, 1.0 - np.abs(self._mh[t] - self.thr))
            delta = (dout[t] * sg).astype(np.float32)
            dW += self._si[t].T @ delta
            db += delta.sum(0)
            din[t] = delta @ self.W.T
        _adam_step(self.W, dW / T, self.sW, self.lr)
        _adam_step(self.b, db / T, self.sb, self.lr)
        return din


class SNN:
    """3‑layer LIF Spiking Neural Network."""

    def __init__(self, n_in, n_h1, n_h2, n_out, T=100, lr=1e-3, tau_mem=20.0):
        self.T = T
        self.n_in = n_in
        self.n_out = n_out
        self.l1 = LIFLayer(n_in, n_h1, tau_mem=tau_mem, threshold=0.5, lr=lr)
        self.l2 = LIFLayer(n_h1, n_h2, tau_mem=tau_mem, threshold=0.5, lr=lr)
        self.l3 = LIFLayer(n_h2, n_out, tau_mem=tau_mem, threshold=0.5, lr=lr)
        self.name = "SNN (LIF)"

    def forward(self, spk_in):
        h1 = self.l1.forward(spk_in)
        h2 = self.l2.forward(h1)
        o = self.l3.forward(h2)
        return _softmax(o.mean(0))

    def loss(self, probs, labels):
        return -np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-9, 1.0)).mean()

    def backward(self, probs, labels):
        n = len(labels)
        g = probs.copy()
        g[np.arange(n), labels] -= 1.0
        g /= n
        g_T = np.tile(g.astype(np.float32)[None], (self.T, 1, 1)) / self.T
        gh2 = self.l3.backward(g_T)
        gh1 = self.l2.backward(gh2)
        self.l1.backward(gh1)

    def predict(self, X, mc_runs=20):
        acc = np.zeros((len(X), self.n_out), dtype=np.float32)
        for _ in range(mc_runs):
            acc += self.forward(rate_encode(X, self.T))
        return (acc / mc_runs).argmax(1)


# ──────────────────────────────────────────────────────────────────────────────
# 2.  Standard ANN  (Multi‑Layer Perceptron)
# ──────────────────────────────────────────────────────────────────────────────

class ANNLayer:
    """Dense layer with ReLU (or linear for output) + Adam."""

    def __init__(self, n_in, n_out, activation="relu", lr=1e-3):
        self.W = (np.random.randn(n_in, n_out) * np.sqrt(2.0 / n_in)).astype(np.float32)
        self.b = np.zeros(n_out, dtype=np.float32)
        self.act = activation
        self.lr = lr
        self.sW = {"m": np.zeros_like(self.W), "v": np.zeros_like(self.W), "t": 0}
        self.sb = {"m": np.zeros_like(self.b), "v": np.zeros_like(self.b), "t": 0}

    def forward(self, X):
        self._X = X
        self._Z = X @ self.W + self.b
        if self.act == "relu":
            self._A = np.maximum(0, self._Z)
        else:
            self._A = self._Z
        return self._A

    def backward(self, dout):
        if self.act == "relu":
            dout = dout * (self._Z > 0).astype(np.float32)
        dW = self._X.T @ dout / len(dout)
        db = dout.mean(0)
        din = dout @ self.W.T
        _adam_step(self.W, dW, self.sW, self.lr)
        _adam_step(self.b, db, self.sb, self.lr)
        return din


class ANN:
    """3‑layer MLP for classification."""

    def __init__(self, n_in, n_h1, n_h2, n_out, lr=1e-3):
        self.n_in = n_in
        self.n_out = n_out
        self.T = 1  # dummy for interface compat
        self.l1 = ANNLayer(n_in, n_h1, activation="relu", lr=lr)
        self.l2 = ANNLayer(n_h1, n_h2, activation="relu", lr=lr)
        self.l3 = ANNLayer(n_h2, n_out, activation="linear", lr=lr)
        self.name = "ANN (MLP)"

    def forward_raw(self, X):
        """Return raw softmax probabilities for a batch."""
        h1 = self.l1.forward(X)
        h2 = self.l2.forward(h1)
        logits = self.l3.forward(h2)
        return _softmax(logits)

    # spike‑compatible interface (X already in [0,1])
    def forward(self, spk_in):
        """Accept either (T,B,D) spike tensor or (B,D) continuous input."""
        if spk_in.ndim == 3:
            X = spk_in.mean(0)
        else:
            X = spk_in
        return self.forward_raw(X)

    def loss(self, probs, labels):
        return -np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-9, 1.0)).mean()

    def backward(self, probs, labels):
        n = len(labels)
        g = probs.copy()
        g[np.arange(n), labels] -= 1.0
        g /= n
        g2 = self.l3.backward(g)
        g1 = self.l2.backward(g2)
        self.l1.backward(g1)

    def predict(self, X, mc_runs=1):
        return self.forward_raw(X).argmax(1)


# ──────────────────────────────────────────────────────────────────────────────
# 3.  ANN → SNN Conversion  (Weight‑Normalised Integrate‑and‑Fire)
# ──────────────────────────────────────────────────────────────────────────────

class IFLayer:
    """Pure Integrate‑and‑Fire (no leak) with threshold = max activation."""

    def __init__(self, W, b, threshold=1.0):
        self.W = W.copy()
        self.b = b.copy()
        self.thr = np.float32(threshold)

    def forward(self, spk_in):
        T, B, _ = spk_in.shape
        n_out = self.W.shape[1]
        mem = np.zeros((B, n_out), dtype=np.float32)
        out = np.zeros((T, B, n_out), dtype=np.float32)
        for t in range(T):
            mem += spk_in[t] @ self.W + self.b
            spk = (mem >= self.thr).astype(np.float32)
            mem -= self.thr * spk
            out[t] = spk
        return out


class ConvertedSNN:
    """
    ANN‑to‑SNN conversion via data‑based weight normalisation.
    
    Process:
        1. Copy trained ANN weights.
        2. For each layer, normalise weights by the max activation observed
           on calibration data → threshold is set to 1.0.
        3. Run with IF neurons at inference time.
    """

    def __init__(self, ann_model, X_calib, T=100):
        self.T = T
        self.n_in = ann_model.n_in
        self.n_out = ann_model.n_out
        self.name = "Converted SNN"

        # ---- Calibration pass to find max activations per layer ----
        h = X_calib.copy()
        layers_data = []
        for layer in [ann_model.l1, ann_model.l2, ann_model.l3]:
            z = h @ layer.W + layer.b
            if layer.act == "relu":
                a = np.maximum(0, z)
            else:
                a = z
            max_act = np.maximum(np.abs(a).max(0), 1e-5)
            layers_data.append((layer.W.copy(), layer.b.copy(), max_act))
            h = a

        # ---- Build normalised IF layers ----
        self.layers = []
        scale_prev = np.ones(ann_model.n_in, dtype=np.float32)
        for (W, b, max_act) in layers_data:
            W_norm = (W / max_act[None]) * scale_prev[:, None]
            b_norm = b / max_act
            self.layers.append(IFLayer(W_norm, b_norm, threshold=1.0))
            scale_prev = max_act  # pass normalisation to next layer

    def forward(self, spk_in):
        h = spk_in
        for layer in self.layers:
            h = layer.forward(h)
        return _softmax(h.mean(0))

    def loss(self, probs, labels):
        return -np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-9, 1.0)).mean()

    def predict(self, X, mc_runs=20, T_override=None):
        T = T_override if T_override else self.T
        acc = np.zeros((len(X), self.n_out), dtype=np.float32)
        for _ in range(mc_runs):
            acc += self.forward(rate_encode(X, T))
        return (acc / mc_runs).argmax(1)

    def predict_at_timesteps(self, X, y, timesteps, mc_runs=10):
        """Return accuracy at each given timestep — for conversion quality plots."""
        accuracies = []
        for T in timesteps:
            preds = self.predict(X, mc_runs=mc_runs, T_override=T)
            accuracies.append((preds == y).mean())
        return accuracies


# ──────────────────────────────────────────────────────────────────────────────
# 4.  Parametric LIF SNN  (Learnable τ)
# ──────────────────────────────────────────────────────────────────────────────

class PLIFLayer:
    """
    Parametric LIF:  α = sigmoid(log_alpha) so τ is learned per neuron.
    """

    def __init__(self, n_in, n_out, tau_mem=20.0, threshold=0.5, lr=1e-3):
        self.W = (np.random.randn(n_in, n_out) * np.sqrt(2.0 / n_in)).astype(np.float32)
        self.b = np.zeros(n_out, dtype=np.float32)
        # learnable log_alpha → alpha = sigmoid(log_alpha)
        init_alpha = np.exp(-1.0 / tau_mem)
        self.log_alpha = np.full(n_out, np.log(init_alpha / (1 - init_alpha + 1e-7)),
                                 dtype=np.float32)
        self.thr = np.float32(threshold)
        self.lr = lr
        self.sW = {"m": np.zeros_like(self.W), "v": np.zeros_like(self.W), "t": 0}
        self.sb = {"m": np.zeros_like(self.b), "v": np.zeros_like(self.b), "t": 0}
        self.sA = {"m": np.zeros_like(self.log_alpha), "v": np.zeros_like(self.log_alpha), "t": 0}

    def _sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

    def forward(self, spk_in):
        T, B, _ = spk_in.shape
        n_out = self.W.shape[1]
        alpha = self._sigmoid(self.log_alpha)
        mem = np.zeros((B, n_out), dtype=np.float32)
        self._si = spk_in
        self._mh = np.empty((T, B, n_out), dtype=np.float32)
        self._sh = np.empty((T, B, n_out), dtype=np.float32)
        self._alpha = alpha
        self._mem_prev = np.empty((T, B, n_out), dtype=np.float32)
        for t in range(T):
            self._mem_prev[t] = mem.copy()
            mem = alpha * mem + spk_in[t] @ self.W + self.b
            spk = (mem >= self.thr).astype(np.float32)
            mem -= self.thr * spk
            self._mh[t] = mem
            self._sh[t] = spk
        return self._sh

    def backward(self, dout):
        T = dout.shape[0]
        dW = np.zeros_like(self.W)
        db = np.zeros_like(self.b)
        d_log_alpha = np.zeros_like(self.log_alpha)
        din = np.zeros_like(self._si)
        alpha = self._alpha
        for t in range(T):
            sg = np.maximum(0.0, 1.0 - np.abs(self._mh[t] - self.thr))
            delta = (dout[t] * sg).astype(np.float32)
            dW += self._si[t].T @ delta
            db += delta.sum(0)
            din[t] = delta @ self.W.T
            # gradient w.r.t. log_alpha through mem = alpha * mem_prev + ...
            d_alpha = (delta * self._mem_prev[t]).sum(0)
            d_log_alpha += d_alpha * alpha * (1 - alpha)

        _adam_step(self.W, dW / T, self.sW, self.lr)
        _adam_step(self.b, db / T, self.sb, self.lr)
        _adam_step(self.log_alpha, d_log_alpha / T, self.sA, self.lr)
        return din


class PLIFSNN:
    """3‑layer Parametric LIF SNN with learnable time constants."""

    def __init__(self, n_in, n_h1, n_h2, n_out, T=100, lr=1e-3, tau_mem=20.0):
        self.T = T
        self.n_in = n_in
        self.n_out = n_out
        self.l1 = PLIFLayer(n_in, n_h1, tau_mem=tau_mem, threshold=0.5, lr=lr)
        self.l2 = PLIFLayer(n_h1, n_h2, tau_mem=tau_mem, threshold=0.5, lr=lr)
        self.l3 = PLIFLayer(n_h2, n_out, tau_mem=tau_mem, threshold=0.5, lr=lr)
        self.name = "PLIF SNN"

    def forward(self, spk_in):
        h1 = self.l1.forward(spk_in)
        h2 = self.l2.forward(h1)
        o = self.l3.forward(h2)
        return _softmax(o.mean(0))

    def loss(self, probs, labels):
        return -np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-9, 1.0)).mean()

    def backward(self, probs, labels):
        n = len(labels)
        g = probs.copy()
        g[np.arange(n), labels] -= 1.0
        g /= n
        g_T = np.tile(g.astype(np.float32)[None], (self.T, 1, 1)) / self.T
        gh2 = self.l3.backward(g_T)
        gh1 = self.l2.backward(gh2)
        self.l1.backward(gh1)

    def predict(self, X, mc_runs=20):
        acc = np.zeros((len(X), self.n_out), dtype=np.float32)
        for _ in range(mc_runs):
            acc += self.forward(rate_encode(X, self.T))
        return (acc / mc_runs).argmax(1)

    def get_learned_taus(self):
        """Return learned τ values for visualisation."""
        taus = {}
        for i, layer in enumerate([self.l1, self.l2, self.l3], 1):
            alpha = layer._sigmoid(layer.log_alpha)
            tau = -1.0 / np.log(alpha + 1e-8)
            taus[f"Layer {i}"] = tau
        return taus


# ──────────────────────────────────────────────────────────────────────────────
# 5.  Adaptive LIF SNN  (Dynamic Threshold)
# ──────────────────────────────────────────────────────────────────────────────

class ALIFLayer:
    """
    Adaptive LIF neuron:
        • threshold = thr_base + β * adaptation_variable
        • adaptation decays exponentially (τ_adapt) and jumps by +1 on spike
    """

    def __init__(self, n_in, n_out, tau_mem=20.0, tau_adapt=100.0,
                 thr_base=0.5, beta=0.1, lr=1e-3):
        self.W = (np.random.randn(n_in, n_out) * np.sqrt(2.0 / n_in)).astype(np.float32)
        self.b = np.zeros(n_out, dtype=np.float32)
        self.alpha = np.float32(np.exp(-1.0 / tau_mem))
        self.rho = np.float32(np.exp(-1.0 / tau_adapt))
        self.thr_base = np.float32(thr_base)
        self.beta = np.float32(beta)
        self.lr = lr
        self.sW = {"m": np.zeros_like(self.W), "v": np.zeros_like(self.W), "t": 0}
        self.sb = {"m": np.zeros_like(self.b), "v": np.zeros_like(self.b), "t": 0}

    def forward(self, spk_in):
        T, B, _ = spk_in.shape
        n_out = self.W.shape[1]
        mem = np.zeros((B, n_out), dtype=np.float32)
        adapt = np.zeros((B, n_out), dtype=np.float32)
        self._si = spk_in
        self._mh = np.empty((T, B, n_out), dtype=np.float32)
        self._sh = np.empty((T, B, n_out), dtype=np.float32)
        self._th = np.empty((T, B, n_out), dtype=np.float32)  # effective threshold
        for t in range(T):
            thr_eff = self.thr_base + self.beta * adapt
            mem = self.alpha * mem + spk_in[t] @ self.W + self.b
            spk = (mem >= thr_eff).astype(np.float32)
            mem -= thr_eff * spk
            adapt = self.rho * adapt + spk  # adaptation grows on spike
            self._mh[t] = mem
            self._sh[t] = spk
            self._th[t] = thr_eff
        return self._sh

    def backward(self, dout):
        T = dout.shape[0]
        dW = np.zeros_like(self.W)
        db = np.zeros_like(self.b)
        din = np.zeros_like(self._si)
        for t in range(T):
            sg = np.maximum(0.0, 1.0 - np.abs(self._mh[t] - self._th[t]))
            delta = (dout[t] * sg).astype(np.float32)
            dW += self._si[t].T @ delta
            db += delta.sum(0)
            din[t] = delta @ self.W.T
        _adam_step(self.W, dW / T, self.sW, self.lr)
        _adam_step(self.b, db / T, self.sb, self.lr)
        return din


class ALIFSNN:
    """3‑layer Adaptive LIF SNN with spike‑frequency adaptation."""

    def __init__(self, n_in, n_h1, n_h2, n_out, T=100, lr=1e-3,
                 tau_mem=20.0, tau_adapt=100.0, beta=0.1):
        self.T = T
        self.n_in = n_in
        self.n_out = n_out
        self.l1 = ALIFLayer(n_in, n_h1, tau_mem=tau_mem, tau_adapt=tau_adapt,
                            thr_base=0.5, beta=beta, lr=lr)
        self.l2 = ALIFLayer(n_h1, n_h2, tau_mem=tau_mem, tau_adapt=tau_adapt,
                            thr_base=0.5, beta=beta, lr=lr)
        self.l3 = ALIFLayer(n_h2, n_out, tau_mem=tau_mem, tau_adapt=tau_adapt,
                            thr_base=0.5, beta=beta, lr=lr)
        self.name = "ALIF SNN"

    def forward(self, spk_in):
        h1 = self.l1.forward(spk_in)
        h2 = self.l2.forward(h1)
        o = self.l3.forward(h2)
        return _softmax(o.mean(0))

    def loss(self, probs, labels):
        return -np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-9, 1.0)).mean()

    def backward(self, probs, labels):
        n = len(labels)
        g = probs.copy()
        g[np.arange(n), labels] -= 1.0
        g /= n
        g_T = np.tile(g.astype(np.float32)[None], (self.T, 1, 1)) / self.T
        gh2 = self.l3.backward(g_T)
        gh1 = self.l2.backward(gh2)
        self.l1.backward(gh1)

    def predict(self, X, mc_runs=20):
        acc = np.zeros((len(X), self.n_out), dtype=np.float32)
        for _ in range(mc_runs):
            acc += self.forward(rate_encode(X, self.T))
        return (acc / mc_runs).argmax(1)
