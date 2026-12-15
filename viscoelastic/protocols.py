"""Spatially homogeneous, three-dimensional velocity-gradient histories."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np


@dataclass(frozen=True)
class Protocol:
    name: str
    split: str
    kind: str
    amplitude: float
    frequency: float = 0.0
    duration: float = 12.0

    def __post_init__(self):
        if not self.name or self.split not in ("train", "val", "test"):
            raise ValueError("A protocol needs a name and a train/val/test split.")
        if self.kind not in ("startup", "oscillatory", "reversal", "extension", "cessation",
                             "double_reversal", "ramp", "shear_extension", "random"):
            raise ValueError(f"Unknown protocol kind: {self.kind}")
        if not np.isfinite([self.amplitude, self.frequency, self.duration]).all():
            raise ValueError("Flow parameters must be finite.")
        if self.duration <= 0 or (self.kind == "oscillatory" and self.frequency <= 0):
            raise ValueError("Duration and oscillation frequency must be positive.")


def default_protocols(duration=12.0):
    """Training and held-out flows. Amplitudes are rates; frequency is in rad/time."""
    return [
        Protocol("shear_low", "train", "startup", 0.5, duration=duration),
        Protocol("shear_mid", "train", "startup", 1.5, duration=duration),
        Protocol("shear_high", "train", "startup", 3.0, duration=duration),
        *(Protocol(f"osc_a{amp}_w{omega}", "train", "oscillatory", amp, omega, duration)
          for amp in (1, 3) for omega in (1, 2)),
        Protocol("extension_low", "train", "extension", 0.25, duration=duration),
        Protocol("extension_high", "train", "extension", 0.6, duration=duration),
        Protocol("reversal", "test", "reversal", -1.5, duration=duration),
        Protocol("osc_unseen_mid", "test", "oscillatory", 3.0, 1.5, duration),
        Protocol("osc_unseen_fast", "test", "oscillatory", 1.0, 2.75, duration),
        Protocol("extension_unseen", "test", "extension", 0.8, duration=duration),
    ]


def expanded_protocols(duration=8.):
    """Original training set, then one validation and three new tests per family.

    Each row lists the validation case first. The four earlier test cases are
    deliberately excluded. Only oscillatory shear has a nonzero frequency.
    """
    families = {
        "startup": (1.8, 0.85, 2.25, 2.8),
        "oscillatory": ((1.6, 1.7), (1.25, 0.75), (2.4, 1.35), (2.8, 2.4)),
        "extension": (0.675, 0.325, 0.525, 0.825),
        "cessation": (1.75, 0.9, 2.2, 2.75),
        "double_reversal": (-1.8, 1.05, 2.1, -2.65),
        "ramp": (1.85, 1.1, 2.25, 2.9),
        "shear_extension": (1.6, 0.95, -1.9, 2.45),
        "random": (1.85, 1.5, 2., 2.5),
    }
    result = [p for p in default_protocols(duration) if p.split == "train"]
    for split, indices in (("val", (0,)), ("test", (1, 2, 3))):
        for kind, cases in families.items():
            for i in indices:
                name = f"val_{kind}" if split == "val" else f"test_{kind}_{i}"
                amplitude, frequency = cases[i] if kind == "oscillatory" else (cases[i], 0.)
                result.append(Protocol(name, split, kind, amplitude, frequency, duration))
    return result


def switch_times(protocol):
    """Times of discontinuous rate changes. All piecewise-constant flows hold their last rate."""
    duration = protocol.duration
    if protocol.kind in ("reversal", "cessation", "shear_extension"):
        return (duration / 2,)
    if protocol.kind == "double_reversal":
        return (duration / 4, 3 * duration / 4)
    if protocol.kind == "random":
        return tuple(i * duration / 8 for i in range(1, 8))
    return ()


def _random_rates(protocol):
    """Eight fixed (shear, extension) pairs, independent of the particle or training seed."""
    key = sha256(("flow:" + protocol.name).encode("utf-8")).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(key, "little")))
    rates = rng.uniform(-1., 1., (8, 2)) * [protocol.amplitude, 0.35]
    return np.round(rates, 2) + 0.  # Avoid printing negative zero for rounded rates.


def protocol_description(protocol):
    """Describe the imposed rates in dimensionless time, including all random segments."""
    a = protocol.amplitude
    kind = protocol.kind
    if kind == "startup":
        return f"Constant shear rate {a:g}"
    if kind == "oscillatory":
        return f"Shear rate {a:g} cos({protocol.frequency:g} t)"
    if kind == "extension":
        return f"Planar extension at rate {a:g}"
    if kind == "ramp":
        return f"Shear rate increases linearly from 0 to {a:g} over {protocol.duration:g} time units, then holds"
    if kind == "shear_extension":
        return f"Shear rate {a:g} until t={protocol.duration/2:g}, then planar extension at rate {abs(a)/5:g}"
    if kind == "random":
        pairs = ", ".join(f"({shear:g}, {extension:g})" for shear, extension in _random_rates(protocol))
        return f"Successive (shear, planar extension) rates {pairs}, each held for {protocol.duration/8:g} time units"
    if kind == "double_reversal":
        first, second = switch_times(protocol)
        return f"Shear rate {a:g}, then {-a:g} at t={first:g}, then {a:g} at t={second:g}"
    after = 0. if kind == "cessation" else -a
    return f"Shear rate {a:g}, then {after:g} at t={protocol.duration/2:g}"


def gradient(protocol, time):
    """K_ij = du_i/dx_j. The new rate applies at the instant of each switch."""
    time = np.asarray(time, dtype=np.float64)
    matrix = np.zeros(time.shape + (3, 3))
    if protocol.kind == "extension":
        matrix[..., 0, 0] = protocol.amplitude
        matrix[..., 1, 1] = -protocol.amplitude
    elif protocol.kind == "oscillatory":
        matrix[..., 0, 1] = protocol.amplitude * np.cos(protocol.frequency * time)
    elif protocol.kind == "reversal":
        matrix[..., 0, 1] = np.where(time < protocol.duration / 2,
                                      protocol.amplitude, -protocol.amplitude)
    elif protocol.kind == "cessation":
        matrix[..., 0, 1] = np.where(time < protocol.duration / 2, protocol.amplitude, 0.)
    elif protocol.kind == "double_reversal":
        first, second = switch_times(protocol)
        matrix[..., 0, 1] = np.where((time >= first) & (time < second),
                                      -protocol.amplitude, protocol.amplitude)
    elif protocol.kind == "ramp":
        matrix[..., 0, 1] = protocol.amplitude * np.clip(time / protocol.duration, 0., 1.)
    elif protocol.kind in ("shear_extension", "random"):
        if protocol.kind == "random":
            index = np.searchsorted(switch_times(protocol), time, side="right")
            rates = _random_rates(protocol)[index]
            shear, extension = rates[..., 0], rates[..., 1]
        else:
            before = time < protocol.duration / 2
            shear = np.where(before, protocol.amplitude, 0.)
            extension = np.where(before, 0., abs(protocol.amplitude) / 5)
        matrix[..., 0, 1] = shear
        matrix[..., 0, 0] = extension
        matrix[..., 1, 1] = -extension
    else:
        matrix[..., 0, 1] = protocol.amplitude
    return matrix


def stage_gradients(protocol, t, substeps=1):
    """K at left/midpoint/right of each integration substep, shape (T-1,L,3,3,3).

    At a switch the final RK stage of the incoming step uses the old rate,
    and the first stage of the outgoing step uses the new rate. A longer t
    array extends the original protocol, preserving its specified switch time.
    """
    t = np.asarray(t, dtype=np.float64)
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Expected at least two strictly increasing finite observation times.")
    if not isinstance(substeps, (int, np.integer)) or substeps < 1:
        raise ValueError("substeps must be a positive integer.")
    edges = np.linspace(t[:-1], t[1:], substeps + 1, axis=1)
    left, right = edges[:, :-1], edges[:, 1:]
    mid = (left + right) / 2
    stages = np.stack((left, mid, right), axis=-1)
    switches = switch_times(protocol)
    for switch in switches:
        tolerance = 16 * np.finfo(float).eps * max(1., abs(switch))
        if np.any((left < switch - tolerance) & (right > switch + tolerance)):
            if protocol.kind == "reversal":
                raise ValueError("The shear reversal must be an integration substep boundary.")
            raise ValueError(f"{protocol.name} needs an integration substep boundary at t={switch:g}.")
    if switches:
        # Each discontinuous protocol is constant inside a substep. Evaluating
        # at its midpoint takes the correct one-sided value at both endpoints.
        stages = np.broadcast_to(mid[..., None], stages.shape)
    return gradient(protocol, stages)
