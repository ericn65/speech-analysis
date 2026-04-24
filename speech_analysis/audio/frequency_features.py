import librosa
import numpy as np
import pandas as pd

from speech_analysis.audio.base_extractor import BaseAudioFeatureExtractor
from speech_analysis.utils.feature_summarize import summarize_feature


class FrequencyFeatureExtractor(BaseAudioFeatureExtractor):
    """
    Extractor for frequency-based audio features.

    Methods
    -------
    extract(signal: np.ndarray, sample_rate: int) -> pd.DataFrame
        Extract frequency-based audio features from the given signal.
    """

    name = "frequency_feature_extractor"

    def extract(self, signal: np.ndarray, sample_rate: int) -> pd.DataFrame:
        """
        Extract frequency-based audio features from the given signal.

        Parameters
        ----------
        signal : np.ndarray
            The audio signal from which to extract features.
        sample_rate : int
            The sample rate of the audio signal.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the extracted frequency-based audio features.
        """
        features: dict[str, float] = {}

        centroid = librosa.feature.spectral_centroid(
            y=signal, sr=sample_rate, n_fft=1024, hop_length=512
        )[0]
        features |= summarize_feature(centroid, "spectral_centroid")

        bandwidth = librosa.feature.spectral_bandwidth(
            y=signal, sr=sample_rate, n_fft=1024, hop_length=512
        )[0]
        features |= summarize_feature(bandwidth, "spectral_bandwidth")

        rolloff = librosa.feature.spectral_rolloff(
            y=signal, sr=sample_rate, n_fft=1024, hop_length=512
        )[0]
        features |= summarize_feature(rolloff, "spectral_rolloff")

        flatness = librosa.feature.spectral_flatness(
            y=signal, n_fft=1024, hop_length=512
        )[0]
        features |= summarize_feature(flatness, "spectral_flatness")

        contrast = librosa.feature.spectral_contrast(
            y=signal, sr=sample_rate, n_fft=1024, hop_length=512
        )
        for i, band in enumerate(contrast, start=1):
            features |= summarize_feature(band, f"spectral_contrast_{i}")

        return pd.DataFrame([features])
