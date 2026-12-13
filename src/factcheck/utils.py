"""Small helpers shared by the other modules."""


def get_device() -> str:
    """Return the best available device for PyTorch models: "cuda", "mps" (Apple Silicon) or "cpu"."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
