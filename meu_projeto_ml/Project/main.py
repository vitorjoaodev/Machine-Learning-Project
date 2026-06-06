import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    classification_report, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay
)
from imblearn.over_sampling import SMOTE

# ── 1. CARREGAMENTO E EDA BÁSICA ──────────────────────────────────────────────
df = pd.read_csv("data.csv")

print("Shape:", df.shape)
print("\nValores nulos:\n", df.isnull().sum())
print("\nDistribuição das classes:")
print(df["Class"].value_counts(normalize=True).rename({0: "Legítima", 1: "Fraude"}))

# Visualizar distribuição de fraude vs. legítima
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Distribuição do valor das transações por classe
for classe, label in [(0, "Legítima"), (1, "Fraude")]:
    axes[0].hist(
        df[df["Class"] == classe]["Amount"],
        bins=50, alpha=0.6, label=label
    )
axes[0].set_title("Distribuição de Amount por Classe")
axes[0].set_xlabel("Amount")
axes[0].legend()

# Distribuição temporal
for classe, label in [(0, "Legítima"), (1, "Fraude")]:
    axes[1].hist(
        df[df["Class"] == classe]["Time"],
        bins=50, alpha=0.6, label=label
    )
axes[1].set_title("Distribuição de Time por Classe")
axes[1].set_xlabel("Time (segundos)")
axes[1].legend()

plt.tight_layout()
plt.savefig("eda_distributions.png", dpi=150)
plt.show()

# ── 2. FEATURE ENGINEERING ────────────────────────────────────────────────────
# Escalamento de Amount (PCA features V1-V28 já estão normalizadas pelo dataset)
scaler = StandardScaler()
df["Amount_scaled"] = scaler.fit_transform(df[["Amount"]])

# Feature de tendência temporal: hora do dia (o dataset mede em segundos)
# Transações de madrugada têm padrão diferente de fraude
df["Hour"] = (df["Time"] // 3600) % 24

# Feature baseada em anomalia: desvio do amount em relação à média geral
# Transações com valor muito fora do padrão são suspeitas
df["Amount_zscore"] = (df["Amount"] - df["Amount"].mean()) / df["Amount"].std()

# Removemos colunas originais que foram substituídas ou são redundantes
df = df.drop(columns=["Time", "Amount"])

# ── 3. DIVISÃO TREINO/TESTE ───────────────────────────────────────────────────
X = df.drop("Class", axis=1)
y = df["Class"]

# Estratificamos para preservar a proporção de fraudes no teste
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# SMOTE aplicado SOMENTE no treino — o teste permanece com dados reais
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

# ── 4. DEFINIÇÃO DOS MODELOS ──────────────────────────────────────────────────
# Cada modelo usa class_weight ou scale_pos_weight como estratégia adicional
# para desbalanceamento, complementando o SMOTE
modelos = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, class_weight="balanced", random_state=42
    ),
    "XGBoost": XGBClassifier(
        n_estimators=100,
        # scale_pos_weight compensa o desbalanceamento original
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        eval_metric="logloss",
        random_state=42
    ),
    "Neural Network": MLPClassifier(
        hidden_layer_sizes=(64, 32),  # duas camadas com regularização implícita
        alpha=0.001,                  # L2 regularization
        max_iter=300,
        random_state=42
    ),
}

# ── 5. TREINAMENTO, AVALIAÇÃO E VISUALIZAÇÕES ─────────────────────────────────
resultados = {}  # para comparar AUC-ROC no final

fig_cm, axes_cm = plt.subplots(2, 2, figsize=(12, 10))
fig_cm.suptitle("Matrizes de Confusão", fontsize=14)

for idx, (nome, modelo) in enumerate(modelos.items()):
    # Treinamos com dados balanceados pelo SMOTE
    modelo.fit(X_train_sm, y_train_sm)

    y_pred  = modelo.predict(X_test)
    y_proba = modelo.predict_proba(X_test)[:, 1]
    auc     = roc_auc_score(y_test, y_proba)

    resultados[nome] = auc

    print(f"\n{'='*50}")
    print(f"  {nome}")
    print('='*50)
    # target_names deixa o relatório mais legível do que 0/1
    print(classification_report(y_test, y_pred, target_names=["Legítima", "Fraude"]))
    print(f"AUC-ROC: {auc:.4f}")

    # Matriz de confusão por modelo
    ax = axes_cm[idx // 2][idx % 2]
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred,
        display_labels=["Legítima", "Fraude"],
        ax=ax, colorbar=False
    )
    ax.set_title(nome)

plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150)
plt.show()

# ── 6. COMPARAÇÃO DE AUC-ROC ENTRE MODELOS ───────────────────────────────────
plt.figure(figsize=(8, 4))
plt.bar(resultados.keys(), resultados.values(), color="steelblue")
plt.ylim(0.8, 1.0)  # zoom útil: diferenças acima de 0.8 são o que importa
plt.ylabel("AUC-ROC")
plt.title("Comparação de AUC-ROC por Modelo")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("auc_comparison.png", dpi=150)
plt.show()

# ── 7. CURVAS ROC (todos os modelos no mesmo gráfico) ─────────────────────────
fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
for nome, modelo in modelos.items():
    RocCurveDisplay.from_estimator(modelo, X_test, y_test, ax=ax_roc, name=nome)
ax_roc.set_title("Curvas ROC — Comparação entre Modelos")
plt.tight_layout()
plt.savefig("roc_curves.png", dpi=150)
plt.show()

print("\n✅ Análise completa. Gráficos salvos como PNG.")