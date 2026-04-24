from enum import StrEnum, auto


class AudioFeatureGroupEnum(StrEnum):
    """Enum for audio feature groups."""

    FREQUENCY = auto()
    ACOUSTIC = auto()
    TEMPORAL = auto()
    VOICE_QUALITY = auto()

    @classmethod
    def all(cls) -> list["AudioFeatureGroupEnum"]:
        """Return a list of all enum members."""
        return list(cls)


class AcousticFeatureEnum(StrEnum):
    """Enum for acoustic audio features."""

    MFCC = "mfcc"
    SPECTRAL_CENTROID = "spectral_centroid"
