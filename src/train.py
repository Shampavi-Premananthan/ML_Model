from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


def main() -> None:
    iris = load_iris()
    features_train, features_test, labels_train, labels_test = train_test_split(
        iris.data,
        iris.target,
        test_size=0.2,
        random_state=42,
        stratify=iris.target,
    )

    model = RandomForestClassifier(random_state=42)
    model.fit(features_train, labels_train)

    predictions = model.predict(features_test)
    print(f"Accuracy: {accuracy_score(labels_test, predictions):.3f}")
    print(
        classification_report(
            labels_test,
            predictions,
            target_names=iris.target_names,
        )
    )


if __name__ == "__main__":
    main()
