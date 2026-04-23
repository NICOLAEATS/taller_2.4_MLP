from credit_risk_mlp import evaluate_credit_model, generate_credit_data, train_credit_mlp
from medical_diagnosis_mlp import evaluate_medical_model, generate_medical_data, train_medical_mlp


def main() -> None:
    X_credit, y_credit = generate_credit_data(n_samples=6000, random_state=42)
    credit_result = train_credit_mlp(X_credit, y_credit, random_state=42)
    evaluate_credit_model(credit_result)

    print("\n" + "=" * 80 + "\n")

    X_medical, y_medical = generate_medical_data(n_samples=5500, random_state=42)
    medical_result = train_medical_mlp(X_medical, y_medical, random_state=42)
    evaluate_medical_model(medical_result)


if __name__ == "__main__":
    main()
