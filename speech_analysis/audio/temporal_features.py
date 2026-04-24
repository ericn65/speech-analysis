import librosa
import numpy as np
import pandas as pd

from speech_analysis.audio.base_extractor import BaseAudioFeatureExtractor
from speech_analysis.config.config import FRAME_SIZE, HOP_LENGTH
from speech_analysis.utils.feature_summarize import summarize_feature


def amplitude_envelope(
    signal: np.ndarray, frame_size: int, hop_length: int
) -> np.ndarray:
    """
    Compute the amplitude envelope feature of an audio signal.

    Parameters
    ----------
    signal : np.ndarray
        The audio signal.
    frame_size : int
        The size of each frame.
    hop_length : int
        The hop length between frames.

    Returns
    -------
    np.ndarray
        The amplitude envelope of the audio signal.
    """
    return np.array(
        [max(signal[i : i + frame_size]) for i in range(0, len(signal), hop_length)]
    )


class TemporalFeatureExtractor(BaseAudioFeatureExtractor):
    """
    Extractor for temporal audio features.

    Methods
    -------
    extract(signal: np.ndarray, sample_rate: int) -> pd.DataFrame
        Extract temporal audio features from the given signal.
    """

    name = "temporal_feature_extractor"

    def extract(self, signal: np.ndarray, sample_rate: int) -> pd.DataFrame:
        """
        Extract temporal audio features from the given signal.

        Parameters
        ----------
        signal : np.ndarray
            The audio signal from which to extract features.
        sample_rate : int
            The sample rate of the audio signal.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the extracted temporal audio features.
        """
        duration = librosa.get_duration(y=signal, sr=sample_rate)

        frame_size = FRAME_SIZE
        hop_length = HOP_LENGTH

        envelope = amplitude_envelope(signal, frame_size, hop_length)

        features: dict[str, float] = {}
        features["duration"] = duration
        features |= summarize_feature(envelope, "amplitude_envelope")

        return pd.DataFrame([features])
