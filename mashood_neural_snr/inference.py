import warnings

warnings.filterwarnings("ignore", category=UserWarning)

import os
import sys
import contextlib
import subprocess
import torch
import torchaudio
from tqdm import tqdm
from df.enhance import enhance, init_df
from torchaudio.transforms import Resample
from .core import align_and_calculate_snr


# --- THE SAFE SILENCER ---
@contextlib.contextmanager
def silence_all():
    """
    1. Redirects stdout/stderr to devnull (Hides Logs)
    2. Mocks subprocess to prevent 'fatal: not a git repo' (Hides Git Error)
    """
    original_check_output = subprocess.check_output
    original_run = subprocess.run

    def dummy_check_output(*args, **kwargs):
        return b""

    def dummy_run(*args, **kwargs):
        return subprocess.CompletedProcess(args, 0, stdout=b"", stderr=b"")

    with open(os.devnull, "w") as devnull:
        with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
            try:
                subprocess.check_output = dummy_check_output
                subprocess.run = dummy_run
                yield
            finally:
                subprocess.check_output = original_check_output
                subprocess.run = original_run


class SNREstimator:
    def __init__(self, device: str = None):
        """
        Args:
            device: 'cuda', 'cpu', or None (auto-detect).
                    If None, uses CUDA when available, otherwise CPU.
        """
        self.model = None
        self.df_state = None
        self.target_sr = None
        self.current_dir = os.path.dirname(os.path.abspath(__file__))
        self.model_path = os.path.join(self.current_dir, "DeepFilterNet3")

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

    def _load_model(self):
        """Load the DeepFilterNet model silently onto the selected device."""
        if self.model is not None:
            return

        with silence_all():
            self.model, self.df_state, _ = init_df(
                model_base_dir=self.model_path, post_filter=True
            )

        self.model = self.model.to(self.device)
        self.target_sr = self.df_state.sr()

    def estimate(self, file_path: str, show_progress: bool = True) -> float:
        loading_needed = self.model is None
        steps_count = 5 if loading_needed else 4

        if show_progress:
            bar = tqdm(total=steps_count, desc="Initializing", unit="step", leave=False)

        if loading_needed:
            if show_progress:
                bar.set_description(f"Loading AI Model [{self.device}]")
            self._load_model()
            if show_progress:
                bar.update(1)

        if show_progress:
            bar.set_description("Loading Audio")
        waveform, orig_sr = torchaudio.load(file_path)
        if show_progress:
            bar.update(1)

        if show_progress:
            bar.set_description("Resampling")
        if orig_sr != self.target_sr:
            resampler = Resample(orig_sr, self.target_sr)
            waveform = resampler(waveform)
        if show_progress:
            bar.update(1)

        if show_progress:
            bar.set_description("Separating Speech and Noise Signals")
        # NOTE: waveform must stay on CPU here — DeepFilterNet's enhance() calls
        # audio.numpy() internally (df_features in df/enhance.py), which fails
        # on CUDA tensors. The model itself runs on self.device; enhance()
        # handles the CPU->GPU transfer internally for computation.
        with silence_all():
            enhanced_tensor = enhance(self.model, self.df_state, waveform)
        if show_progress:
            bar.update(1)

        if show_progress:
            bar.set_description("Calculating SNR")
        noisy_np = waveform.mean(dim=0).squeeze().cpu().numpy()
        enhanced_np = enhanced_tensor.mean(dim=0).squeeze().cpu().numpy()

        snr_val = align_and_calculate_snr(noisy_np, enhanced_np)
        if show_progress:
            bar.update(1)

        if show_progress:
            bar.close()

        print(f"SNR: {snr_val:.2f} dB | Device: {self.device}")
        return snr_val
