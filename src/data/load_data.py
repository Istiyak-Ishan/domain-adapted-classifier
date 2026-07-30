from datasets import load_dataset


def load_imdb():
    """
    Load the IMDB dataset from Hugging Face.

    Returns
    -------
    DatasetDict
        Contains train and test splits.
    """
    dataset = load_dataset("imdb")
    return dataset


if __name__ == "__main__":
    dataset = load_imdb()

    print(dataset)