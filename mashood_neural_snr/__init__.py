from .inference import SNREstimator

_default_estimator = None

def snr(file_path: str, device: str = None) -> float:
    """
    Estimate the Signal-to-Noise Ratio of a speech/voice audio file.

    Args:
        file_path (str): Path to a .wav audio file containing speech.
        device (str, optional): 'cuda' or 'cpu'. Defaults to auto-detect
                                (uses GPU if available, otherwise CPU).

    Returns:
        float: Estimated SNR in decibels (dB).
    """
    global _default_estimator

    # Re-create estimator if device preference changes
    if _default_estimator is None or (
        device is not None and str(_default_estimator.device) != device
    ):
        _default_estimator = SNREstimator(device=device)

    return _default_estimator.estimate(file_path)
