"""
==============================================================================
INDUSTRIAS METALMECANICAS DEL NORTE - EDA (Componente 2)
==============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 140)

OUT = "."
df = pd.read_csv(f"{OUT}/sensores_limpios.csv", parse_dates=['fecha_hora'])

VARS_NUM = ['temperatura_c', 'presion_psi', 'vibracion_mm_s', 'potencia_kw']

# -----------------------------------------------------------------------
# 1. DESCRIPCIÓN GENERAL DEL DATASET
# -----------------------------------------------------------------------
print("="*70)
print("1. DESCRIPCIÓN GENERAL DEL DATASET")
print("="*70)
print(f"Filas: {df.shape[0]}  |  Columnas: {df.shape[1]}")
print(f"Rango de fechas: {df['fecha_hora'].min()}  a  {df['fecha_hora'].max()}")
print(f"Máquinas monitoreadas: {df['maquina_id'].nunique()}")
print("\nTipos de dato:")
print(df.dtypes)

# -----------------------------------------------------------------------
# 2. VALORES FALTANTES, NULOS Y VACÍOS (verificación post-limpieza)
# -----------------------------------------------------------------------
print("\n" + "="*70)
print("2. VALORES FALTANTES / NULOS / VACÍOS")
print("="*70)
nulos = df.isnull().sum()
vacios = (df.select_dtypes(include='object').apply(lambda c: c.astype(str).str.strip().eq('').sum()))
print("Nulos por columna:\n", nulos)
print("\nCadenas vacías por columna (texto):\n", vacios)
print(f"\nTotal de valores faltantes en el dataset limpio: {nulos.sum()}")

# -----------------------------------------------------------------------
# 3. MEDIDAS DE TENDENCIA CENTRAL Y DISPERSIÓN (variables numéricas)
# -----------------------------------------------------------------------
print("\n" + "="*70)
print("3. MEDIDAS DE TENDENCIA CENTRAL - VARIABLES NUMÉRICAS")
print("="*70)
desc_num = df[VARS_NUM].agg(['mean', 'median', lambda s: s.mode().iloc[0], 'std', 'min', 'max',
                              lambda s: s.quantile(.25), lambda s: s.quantile(.75)]).T
desc_num.columns = ['media', 'mediana', 'moda', 'desv_std', 'min', 'max', 'Q1', 'Q3']
print(desc_num.round(2))

print("\n" + "="*70)
print("3b. FRECUENCIAS - VARIABLES CATEGÓRICAS")
print("="*70)
for col in ['maquina_id', 'estado_operativo', 'inspectedby', 'lote_produccion', 'tecnico_responsable']:
    print(f"\n--- {col} ---")
    print(df[col].value_counts())

# -----------------------------------------------------------------------
# 4. HISTOGRAMAS Y DISTRIBUCIÓN DE DATOS
# -----------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
titulos = {
    'temperatura_c': 'Temperatura (°C)',
    'presion_psi': 'Presión (psi)',
    'vibracion_mm_s': 'Vibración (mm/s)',
    'potencia_kw': 'Potencia (kW)',
}
for ax, col in zip(axes.flat, VARS_NUM):
    sns.histplot(df[col], kde=True, ax=ax, color="#3a6ea5", bins=10)
    ax.axvline(df[col].mean(), color='red', linestyle='--', linewidth=1, label='Media')
    ax.axvline(df[col].median(), color='green', linestyle='--', linewidth=1, label='Mediana')
    ax.set_title(f"Distribución de {titulos[col]}")
    ax.set_xlabel(titulos[col])
    ax.legend(fontsize=8)
plt.suptitle("Histogramas y distribución de variables de sensores", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUT}/01_histogramas.png", dpi=150)
plt.close()
print(f"\nGuardado: {OUT}/01_histogramas.png")

# -----------------------------------------------------------------------
# 5. EVALUACIÓN DE OUTLIERS - DIAGRAMAS DE CAJA Y BIGOTES
# -----------------------------------------------------------------------
fig, axes = plt.subplots(1, 4, figsize=(14, 5))
for ax, col in zip(axes, VARS_NUM):
    sns.boxplot(y=df[col], ax=ax, color="#90c2e7")
    sns.stripplot(y=df[col], ax=ax, color="black", alpha=0.4, size=3)
    ax.set_title(titulos[col])
plt.suptitle("Evaluación de outliers - Diagramas de caja y bigotes (post-limpieza)", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUT}/02_boxplots.png", dpi=150)
plt.close()
print(f"Guardado: {OUT}/02_boxplots.png")

# Boxplot de vibración segmentado por estado operativo (insight de negocio)
plt.figure(figsize=(7, 5))
orden = ['OPERATIVO', 'MANTENIMIENTO', 'FALLADO']
sns.boxplot(data=df, x='estado_operativo', y='vibracion_mm_s', order=orden, palette="Set2")
sns.stripplot(data=df, x='estado_operativo', y='vibracion_mm_s', order=orden, color='black', alpha=0.5, size=4)
plt.title("Vibración (mm/s) según estado operativo de la máquina", fontweight='bold')
plt.xlabel("Estado operativo")
plt.ylabel("Vibración (mm/s)")
plt.tight_layout()
plt.savefig(f"{OUT}/03_vibracion_por_estado.png", dpi=150)
plt.close()
print(f"Guardado: {OUT}/03_vibracion_por_estado.png")

# -----------------------------------------------------------------------
# 6. MATRIZ DE CORRELACIÓN Y MAPA DE CALOR
# -----------------------------------------------------------------------
print("\n" + "="*70)
print("6. MATRIZ DE CORRELACIÓN (Pearson)")
print("="*70)
corr = df[VARS_NUM].corr()
print(corr.round(2))

plt.figure(figsize=(6.5, 5.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
            square=True, linewidths=0.5, cbar_kws={"label": "Coeficiente de correlación"})
plt.title("Mapa de correlación - variables de sensores", fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUT}/04_mapa_correlacion.png", dpi=150)
plt.close()
print(f"Guardado: {OUT}/04_mapa_correlacion.png")

# -----------------------------------------------------------------------
# 7. PANEL ADICIONAL: ESTADO OPERATIVO POR MÁQUINA (apoyo a mantenimiento)
# -----------------------------------------------------------------------
plt.figure(figsize=(9, 5))
tabla_estado = pd.crosstab(df['maquina_id'], df['estado_operativo'])
tabla_estado = tabla_estado.reindex(columns=orden, fill_value=0)
tabla_estado.plot(kind='bar', stacked=True, color=["#4caf50", "#ffb300", "#e53935"], ax=plt.gca())
plt.title("Estado operativo por máquina", fontweight='bold')
plt.xlabel("Máquina")
plt.ylabel("Número de lecturas")
plt.legend(title="Estado")
plt.tight_layout()
plt.savefig(f"{OUT}/05_estado_por_maquina.png", dpi=150)
plt.close()
print(f"Guardado: {OUT}/05_estado_por_maquina.png")

print("\nEDA completo. Todas las figuras están en:", OUT)
