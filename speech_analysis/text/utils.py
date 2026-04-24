from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from speech_analysis.config.config import MIN_WORD_LENGTH
from speech_analysis.text.nltk_bootstrap import ensure_nltk_resources
from speech_analysis.utils.enums import LanguageEnum

ensure_nltk_resources()


def tokenize(text: str, language: LanguageEnum) -> list[str]:
    """
    Tokenize the input text into words, filtering out non-alphabetic tokens and those
    shorter than MIN_WORD_LENGTH.

    Parameters
    ----------
    text : str
        The input text to tokenize.
    language : LanguageEnum
        The language of the text.

    Returns
    -------
    tokens : list[str]
        A list of filtered tokens.
    """
    tokens = word_tokenize(text.lower())
    return [t for t in tokens if t.isalpha() and len(t) >= MIN_WORD_LENGTH]


def get_stopwords(language: LanguageEnum) -> set[str]:
    """
    Retrieve the set of stopwords for the specified language.

    Parameters
    ----------
    language : LanguageEnum
        The language for which to retrieve stopwords.

    Returns
    -------
    stopwords : set[str]
        A set of stopwords for the specified language.
    """
    return set(stopwords.words(language.value))
