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


def generate_credit_data(n_samples: int, random_state: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(random_state)

    age = rng.integers(18, 76, size=n_samples)
    salary = np.clip(rng.lognormal(mean=10.6, sigma=0.45, size=n_samples), 9_000, 220_000)
    debt_ratio = np.clip(rng.beta(2.2, 3.3, size=n_samples), 0.0, 1.0)

    wealth_noise = rng.normal(0, 25_000, size=n_samples)
    assets = np.clip((salary * rng.uniform(1.5, 4.8, size=n_samples)) + wealth_noise, 2_000, 1_400_000)

    income_stress = np.clip(1.0 - (salary / 130_000.0), 0.0, 1.0)
    debt_stress = debt_ratio**1.8
    asset_protection = np.exp(-assets / 320_000.0)
    age_factor = ((age < 24) | (age > 67)).astype(float) * 0.18
    interaction = 1.6 * debt_stress * income_stress + 0.6 * np.sin(age / 7.0) * debt_ratio

    logit = (
        -3.10
        + 2.4 * debt_stress
        + 1.7 * income_stress
        + 0.9 * asset_protection
        + 1.1 * interaction
        + age_factor
    )
    default_probability = np.clip(sigmoid(logit), 0.001, 0.999)
    y = rng.binomial(1, default_probability)

    X = pd.DataFrame(
        {
            "edad": age,
            "salario_anual": salary,
            "ratio_deuda": debt_ratio,
            "patrimonio": assets,
        }
    )
    return X, y


@dataclass
class CreditModelResult:
    model: Pipeline
    X_test: pd.DataFrame
    y_test: np.ndarray


def train_credit_mlp(X: pd.DataFrame, y: np.ndarray, random_state: int = 42) -> CreditModelResult:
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
                    hidden_layer_sizes=(32, 16),
                    activation="relu",
                    solver="adam",
                    alpha=1e-4,
                    learning_rate_init=0.001,
                    max_iter=700,
                    early_stopping=True,
                    random_state=random_state,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    return CreditModelResult(model=model, X_test=X_test, y_test=y_test)


def evaluate_credit_model(result: CreditModelResult) -> None:
    proba = result.model.predict_proba(result.X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    print("=== Prediccion de Riesgo Crediticio con MLP ===")
    print(f"AUC-ROC: {roc_auc_score(result.y_test, proba):.4f}")
    print(f"Accuracy: {accuracy_score(result.y_test, pred):.4f}")
    print("\nReporte de clasificacion:")
    print(classification_report(result.y_test, pred, digits=4))

    sample = result.X_test.head(10).copy()
    sample["probabilidad_impago"] = result.model.predict_proba(sample)[:, 1]
    print("Clientes de ejemplo con probabilidad de impago (0-1):")
    print(sample.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrena un MLP para riesgo crediticio.")
    parser.add_argument("--samples", type=int, default=6000, help="Cantidad de clientes simulados")
    parser.add_argument("--seed", type=int, default=42, help="Semilla aleatoria")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    X, y = generate_credit_data(n_samples=args.samples, random_state=args.seed)
    result = train_credit_mlp(X, y, random_state=args.seed)
    evaluate_credit_model(result)


if __name__ == "__main__":
    main()
