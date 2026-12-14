# Home Credit Default Risk: predicción de impago

Competencia interna del **GCI Global 2026**, basada en la competencia de Kaggle de 2018. El objetivo es predecir la **probabilidad de que un cliente no pague su préstamo**. La métrica oficial es **ROC-AUC**.

## Datos

- `train.csv`: 171,202 clientes, 32 variables explicativas y la variable `TARGET`.
- `test.csv`: 61,500 clientes a predecir.
- Clases muy desbalanceadas: solo ~8.07% de los clientes cae en impago.
- Regla de la competencia: **sin datos externos** y con semillas fijas para reproducibilidad.

> Los datos no están en este repo (pesan decenas de MB y pertenecen a la competencia). Se descargan desde la plataforma del curso o desde Kaggle.

## Enfoque

1. **Punto de partida (tutorial, 5 variables)**: regresión logística (AUC validación 0.677) y Random Forest (0.688).
2. **Uso de las 32 variables**: LightGBM con manejo nativo de categóricas.
3. **Nuevas variables**: edad en años, antigüedad laboral, razón crédito/ingreso, razón anualidad/ingreso, razón crédito/precio del bien.
4. **Modelos de boosting**: LightGBM, CatBoost y XGBoost con early stopping.
5. **Ensemble ponderado** de los tres modelos, con pesos elegidos en validación.
6. Validación con hold-out estratificado (80/20, semilla fija).

## Progreso del ROC-AUC en validación

| Modelo | AUC |
|---|---|
| Regresión logística (5 variables) | 0.677 |
| Random Forest (5 variables) | 0.688 |
| LightGBM (32 variables) | 0.748 |
| CatBoost | ~0.752 |
| XGBoost | 0.752 |
| **Ensemble CatBoost + LightGBM + XGBoost** | **~0.754** |

**Leaderboard final:** _(completar cuando se publique el ranking)_

## Notas honestas

- Los pesos del ensemble se eligieron sobre el mismo conjunto de validación, así que el ~0.754 puede ser levemente optimista. Una validación cruzada daría una estimación más sólida.
- Ideas pendientes: validación cruzada estratificada, más ingeniería de variables, ajuste sistemático de hiperparámetros (por ejemplo con Optuna).

## Cómo ejecutarlo

1. Abre `modelo.ipynb` en Google Colab.
2. Monta Drive y ajusta la ruta de la carpeta `Competition` (`%cd`) donde estén `input/train.csv` y `input/test.csv`.
3. Ejecuta las celdas; se genera un CSV en `output/`.

```bash
pip install pandas numpy scikit-learn lightgbm catboost xgboost seaborn
```

## Tecnologías

Python · pandas · scikit-learn · LightGBM · CatBoost · XGBoost
