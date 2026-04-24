import numpy as np
import pandas as pd

from speech_analysis.audio.base_extractor import BaseAudioFeatureExtractor

try:
    import parselmouth

    HAS_PARSELMOUTH = True
except ImportError:
    HAS_PARSELMOUTH = False


class VoiceQualityFeatureExtractor(BaseAudioFeatureExtractor):
    """
    Extract voice quality features such as jitter and shimmer using
    Praat (parselmouth).
    """

    name = "voice_quality"

    def extract(self, signal: np.ndarray, sample_rate: int) -> pd.DataFrame:
        """
        Extract audio features from the given signal.

        Parameters
        ----------
        signal : np.ndarray
            The audio signal from which to extract features.
        sample_rate : int
            The sample rate of the audio signal.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the extracted audio features.
        """
        features: dict[str, float] = {}

        if not HAS_PARSELMOUTH:
            # parselmouth not available, return NaNs
            for key in [
                "jitter_local",
                "jitter_rap",
                "jitter_ppq5",
                "shimmer_local",
                "shimmer_apq3",
                "shimmer_apq5",
            ]:
                features[key] = np.nan
            return pd.DataFrame([features])

        try:
            sound = parselmouth.Sound(signal, sampling_frequency=sample_rate)
            point_process = parselmouth.praat.call(
                sound, "To PointProcess (periodic, cc)", 75, 500
            )

            # ---- JITTER ----
            features["jitter_local"] = parselmouth.praat.call(
                point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3
            )

            features["jitter_rap"] = parselmouth.praat.call(
                point_process, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3
            )

            features["jitter_ppq5"] = parselmouth.praat.call(
                point_process, "Get jitter (ppq5)", 0, 0, 0.0001, 0.02, 1.3
            )

            # ---- SHIMMER ----
            features["shimmer_local"] = parselmouth.praat.call(
                [sound, point_process],
                "Get shimmer (local)",
                0,
                0,
                0.0001,
                0.02,
                1.3,
                1.6,
            )

            features["shimmer_apq3"] = parselmouth.praat.call(
                [sound, point_process],
                "Get shimmer (apq3)",
                0,
                0,
                0.0001,
                0.02,
                1.3,
                1.6,
            )

            features["shimmer_apq5"] = parselmouth.praat.call(
                [sound, point_process],
                "Get shimmer (apq5)",
                0,
                0,
                0.0001,
                0.02,
                1.3,
                1.6,
            )

        except Exception:
            # Not enough voice.
            for key in [
                "jitter_local",
                "jitter_rap",
                "jitter_ppq5",
                "shimmer_local",
                "shimmer_apq3",
                "shimmer_apq5",
            ]:
                features[key] = np.nan

        return pd.DataFrame([features])
