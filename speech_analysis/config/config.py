SAMPLING_RATE: int = 22050
"""Default sampling rate for all audio operations."""

N_MELS: int = 128
"""Number of Mel bands to use when computing Mel spectrograms."""

N_MFCC: int = 13
"""Number of MFCC coefficients to extract."""


MIN_WORD_LENGTH: int = 2
"""Minimum length of a token to be considered a valid word."""

FRAME_SIZE = 1024
"""Frame size for audio feature extraction."""

HOP_LENGTH = 512
"""Hop length for audio feature extraction."""

DEFAULT_PSYCHOLINGUISTIC_CATEGORIES: dict[str, set[str]] = {
    "positive_emotion": {
        "happy",
        "love",
        "great",
        "good",
        "nice",
        "amazing",
        "excellent",
        "joy",
        "pleased",
    },
    "negative_emotion": {
        "sad",
        "bad",
        "angry",
        "hate",
        "terrible",
        "awful",
        "worried",
        "fear",
        "upset",
    },
    "first_person": {
        "i",
        "me",
        "my",
        "mine",
    },
    "second_person": {
        "you",
        "your",
        "yours",
    },
    "third_person": {
        "he",
        "she",
        "they",
        "them",
        "his",
        "her",
        "their",
    },
}
