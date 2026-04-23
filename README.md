# Taller 2.4 - Perceptron Multicapa (MLP)

Este repositorio implementa dos casos de uso con redes neuronales MLP en Python:

1. **Prediccion de Riesgo Crediticio (Finanzas)**
2. **Diagnostico Medico Asistido (Salud)**

Ambos ejemplos usan datos tabulares y salida probabilistica (`0` a `1`) para clasificacion de riesgo.

## Por que usar MLP en estos casos

- La relacion entre variables de entrada y riesgo no es lineal.
- Existen interacciones entre variables (por ejemplo, deuda + bajo salario, o glucosa + IMC).
- Las capas ocultas de un MLP aprenden fronteras de decision complejas que un modelo lineal no capta bien.

## Estructura

- `src/credit_risk_mlp.py`: entrenamiento y evaluacion del modelo de riesgo crediticio.
- `src/medical_diagnosis_mlp.py`: entrenamiento y evaluacion del modelo de diagnostico medico.
- `src/run_all.py`: ejecuta ambos ejemplos en una sola corrida.
- `requirements.txt`: dependencias.

## Requisitos

- Python 3.10+ (recomendado)
- `pip`

Instalacion:

```bash
pip install -r requirements.txt
```

## Ejecucion

### 1) Riesgo crediticio

```bash
python src/credit_risk_mlp.py --samples 6000 --seed 42
```

Entradas del modelo:
- `edad`
- `salario_anual`
- `ratio_deuda`
- `patrimonio`

Salida:
- `probabilidad_impago` (entre 0 y 1)

### 2) Diagnostico medico asistido

```bash
python src/medical_diagnosis_mlp.py --samples 5500 --seed 42
```

Entradas del modelo:
- `glucosa`
- `presion_arterial`
- `imc`
- `edad`

Salida:
- `probabilidad_riesgo` (entre 0 y 1)

### 3) Correr ambos ejemplos

```bash
python src/run_all.py
```

## Metricas reportadas

Cada script imprime:
- `AUC-ROC`
- `Accuracy`
- `classification_report`
- ejemplos de predicciones con probabilidades

## Nota sobre los datos

Para que el proyecto sea ejecutable sin depender de descargas externas, se generan datos simulados con relaciones no lineales realistas.
Si cuentas con un dataset real (CSV o base de datos), puedes reemplazar la funcion de generacion de datos por una carga directa y mantener el mismo pipeline MLP.
