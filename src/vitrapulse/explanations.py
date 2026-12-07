"""Integrated Gradients on a selected model logit, aligned with the original ECG."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn

from vitrapulse.labels import LABEL_ORDER
from vitrapulse.signals import LEAD_ORDER, PreparedSignal, canonical_name

METHOD_VERSION = "ig-midpoint-v1"
STEPS = 32


def _input(
    model: nn.Module, prepared: PreparedSignal, target_index: int
) -> torch.Tensor:
    if not 0 <= target_index < len(LABEL_ORDER):
        raise ValueError("Unknown target index")
    if prepared.model_input_mv is None:
        raise ValueError("An explanation requires a scorable waveform")
    if model.training:
        raise ValueError("Set the inference model to evaluation mode")
    param = next(model.parameters(), None)
    return torch.as_tensor(
        prepared.model_input_mv, device=param.device if param is not None else "cpu"
    )


def _attributions(
    model: nn.Module, x: torch.Tensor, reference: torch.Tensor, target: int
) -> np.ndarray:
    # Midpoints avoid endpoint subgradients at ReLU thresholds.
    delta = x - reference
    gradients = torch.zeros_like(x)
    alphas = (torch.arange(STEPS, device=x.device, dtype=x.dtype) + 0.5) / STEPS
    # Disable cuDNN RNN kernels so eval-mode backward works on CUDA for LSTM models.
    with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
        for batch in alphas.split(8):
            path = (reference + batch[:, None, None] * delta).requires_grad_()
            logits = model(path)[:, target]
            (gradient,) = torch.autograd.grad(logits.sum(), path)
            gradients += gradient.sum(dim=0)
    result = (delta * gradients / STEPS).detach().cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite attribution")
    return result


def explain(model: nn.Module, prepared: PreparedSignal, target_index: int) -> dict:
    x = _input(model, prepared, target_index)
    attrs = _attributions(model, x, torch.zeros_like(x), target_index)
    overlay = []
    for lead in prepared.original:
        name = canonical_name(lead.name)
        values = attrs[LEAD_ORDER.index(name)]
        # Each signed model-input contribution occupies its 10 ms bin on the native trace.
        values = np.repeat(values, int(lead.rate_hz // 100))
        overlay.append(
            {"name": lead.name, "rate_hz": lead.rate_hz, "values": values.tolist()}
        )
    return {
        "target": LABEL_ORDER[target_index],
        "target_index": target_index,
        "method_version": METHOD_VERSION,
        "reference": "zero_mV",
        "steps": STEPS,
        "input_rate_hz": 100,
        "overlay": overlay,
    }


def _cosine(a: np.ndarray, b: np.ndarray) -> float | None:
    scale = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.sum(a * b) / scale) if scale else None


def evaluate_explanation(
    model: nn.Module,
    prepared: PreparedSignal,
    target_index: int,
    *,
    seed: int = 17,
    window_samples: int = 20,
) -> dict:
    """Compare same-lead occlusions, reference sensitivity and randomized weights."""
    x = _input(model, prepared, target_index)
    if not 1 <= window_samples <= x.shape[1] // 3:
        raise ValueError("Insufficient samples for a nonoverlapping matched window")
    zero = torch.zeros_like(x)
    attrs = _attributions(model, x, zero, target_index)
    windows = np.lib.stride_tricks.sliding_window_view(
        np.abs(attrs), window_samples, axis=1
    )
    channel, start = np.unravel_index(windows.sum(axis=-1).argmax(), windows.shape[:2])
    starts = np.arange(windows.shape[1])
    matched = starts[np.abs(starts - start) >= window_samples]
    rng = np.random.default_rng(seed)
    random_start = int(rng.choice(matched))
    occluded = x.repeat(3, 1, 1)
    occluded[1, channel, start : start + window_samples] = 0
    occluded[2, channel, random_start : random_start + window_samples] = 0
    with torch.no_grad():
        logits = model(occluded)[:, target_index].cpu().tolist()
    median = x.median(dim=1, keepdim=True).values.expand_as(x)
    alternate = _attributions(model, x, median, target_index)
    # Reset a COPY on CPU in an isolated random-number context.
    randomized = deepcopy(model).cpu()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        reset = False
        for module in randomized.modules():
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
                reset = True
    if not reset:
        raise ValueError("Model has no resettable weight layers")
    other = _attributions(randomized, x.cpu(), zero.cpu(), target_index)
    return {
        "target": LABEL_ORDER[target_index],
        "seed": seed,
        "lead": LEAD_ORDER[channel],
        "window_samples_100hz": window_samples,
        "highlighted_start": int(start),
        "matched_random_start": random_start,
        "highlighted_logit_change": logits[0] - logits[1],
        "random_logit_change": logits[0] - logits[2],
        "alternative_reference": "per_lead_median_mV",
        "alternative_reference_cosine": _cosine(attrs, alternate),
        "random_weights_cosine": _cosine(attrs, other),
    }
