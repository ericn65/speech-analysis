import librosa
import numpy as np
import pandas as pd

from speech_analysis.audio.base_extractor import BaseAudioFeatureExtractor
from speech_analysis.utils.feature_summarize import summarize_feature


class AcousticFeatureExtractor(BaseAudioFeatureExtractor):
    """
    Extractor for acoustic audio features.

    Methods
    -------
    extract(signal: np.ndarray, sample_rate: int) -> pd.DataFrame
        Extract acoustic audio features from the given signal.
    """

    name = "acoustic_feature_extractor"

    def extract(self, signal: np.ndarray, sample_rate: int) -> pd.DataFrame:
        """
        Extract acoustic audio features from the given signal.

        Parameters
        ----------
        signal : np.ndarray
            The audio signal from which to extract features.
        sample_rate : int
            The sample rate of the audio signal.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the extracted acoustic audio features.
        """
        features: dict[str, float] = {}

        mfccs = librosa.feature.mfcc(
            y=signal, sr=sample_rate, n_mfcc=13, n_fft=1024, hop_length=512
        )
        mfcc_deltas = librosa.feature.delta(mfccs)
        mfcc_delta2 = librosa.feature.delta(mfccs, order=2)

        for i in range(mfccs.shape[0]):
            features |= summarize_feature(mfccs[i], f"mfcc_{i + 1}")
            features |= summarize_feature(mfcc_deltas[i], f"mfcc_{i + 1}_delta")
            features |= summarize_feature(mfcc_delta2[i], f"mfcc_{i + 1}_delta2")

        zero_crossing_rate = librosa.feature.zero_crossing_rate(y=signal)[0]
        features |= summarize_feature(zero_crossing_rate, "zero_crossing_rate")

        rms = librosa.feature.rms(y=signal)[0]
        features |= summarize_feature(rms, "rms")

        return pd.DataFrame([features])
