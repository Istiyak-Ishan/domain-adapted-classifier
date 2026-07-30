from src.data.load_data import load_imdb


def main():
    dataset = load_imdb()

    print(dataset)
    print(dataset["train"])
    print(dataset["train"][0])
    print(dataset["train"][1])
    print(dataset["train"][2])
    print(dataset["train"][3])

    print(len(dataset["train"]))
    print(len(dataset["test"]))

    print(dataset["train"].features)
    print(dataset["train"].features["label"].names)


if __name__ == "__main__":
    main()