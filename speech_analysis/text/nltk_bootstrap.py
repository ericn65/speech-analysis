import nltk


def ensure_nltk_resources() -> None:
    """Ensure that necessary NLTK resources are downloaded."""
    resources = [
        "punkt",
        "punkt_tab",
        "stopwords",
    ]

    for resource in resources:
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(resource, quiet=True)
