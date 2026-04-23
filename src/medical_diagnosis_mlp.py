from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_medical_data(n_samples: int, random_state: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(random_state)

    glucose = np.clip(rng.normal(112, 28, size=n_samples), 65, 260)
    blood_pressure = np.clip(rng.normal(126, 18, size=n_samples), 85, 220)
    bmi = np.clip(rng.normal(28, 6.5, size=n_samples), 15, 60)
    age = rng.integers(18, 86, size=n_samples)

    glucose_risk = np.clip((glucose - 99.0) / 65.0, 0.0, None)
    pressure_risk = np.clip((blood_pressure - 125.0) / 55.0, 0.0, None)
    bmi_risk = np.clip((bmi - 25.0) / 22.0, 0.0, None)
    age_risk = np.clip((age - 42.0) / 34.0, 0.0, None)
    interaction = 1.5 * glucose_risk * bmi_risk + 0.9 * age_risk * pressure_risk

    logit = (
        -2.25
        + 2.6 * glucose_risk
        + 1.6 * bmi_risk
        + 1.1 * pressure_risk
        + 0.8 * age_risk
        + interaction
    )

    risk_probability = np.clip(sigmoid(logit), 0.001, 0.999)
    y = rng.binomial(1, risk_probability)

    X = pd.DataFrame(
        {
            "glucosa": glucose,
            "presion_arterial": blood_pressure,
            "imc": bmi,
            "edad": age,
        }
    )

    return X, y


@dataclass
class MedicalModelResult:
    model: Pipeline
    X_test: pd.DataFrame
    y_test: np.ndarray


def train_medical_mlp(X: pd.DataFrame, y: np.ndarray, random_state: int = 42) -> MedicalModelResult:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=random_state,
        stratify=y,
    )

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(24, 12),
                    activation="relu",
                    solver="adam",
                    alpha=5e-4,
                    learning_rate_init=0.001,
                    max_iter=800,
                    early_stopping=True,
                    random_state=random_state,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)
    return MedicalModelResult(model=model, X_test=X_test, y_test=y_test)


def evaluate_medical_model(result: MedicalModelResult) -> None:
    proba = result.model.predict_proba(result.X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    print("=== Diagnostico Medico Asistido con MLP ===")
    print(f"AUC-ROC: {roc_auc_score(result.y_test, proba):.4f}")
    print(f"Accuracy: {accuracy_score(result.y_test, pred):.4f}")
    print("\nReporte de clasificacion:")
    print(classification_report(result.y_test, pred, digits=4))

    sample = result.X_test.head(10).copy()
    sample["probabilidad_riesgo"] = result.model.predict_proba(sample)[:, 1]
    print("Pacientes de ejemplo con probabilidad de riesgo (0-1):")
    print(sample.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrena un MLP para diagnostico medico asistido.")
    parser.add_argument("--samples", type=int, default=5500, help="Cantidad de pacientes simulados")
    parser.add_argument("--seed", type=int, default=42, help="Semilla aleatoria")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    X, y = generate_medical_data(n_samples=args.samples, random_state=args.seed)
    result = train_medical_mlp(X, y, random_state=args.seed)
    evaluate_medical_model(result)


if __name__ == "__main__":
    main()
