"""
==============================================================================
INDUSTRIAS METALMECANICAS DEL NORTE - LIMPIEZA DE DATOS (Componente 1)
==============================================================================
Autor: Katherin Alejandra Galvez Chiroy
Curso: Seminario 2
Fecha: 20/06/2026

Objetivo: limpiar el dataset crudo de sensores IoT

==============================================================================
"""

import pandas as pd
import numpy as np

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 140)

# -----------------------------------------------------------------------
# PASO 0: CARGA DEL DATASET
# -----------------------------------------------------------------------
RUTA_CRUDO = "Production_RawDataSet.csv"
df = pd.read_csv(RUTA_CRUDO, sep=';')

print("="*70)
print("DIMENSIONES ORIGINALES:", df.shape)
print("="*70)
print(df.head())
print("\nTipos de dato originales:")
print(df.dtypes)
print("\nValores nulos por columna (ANTES de limpiar):")
print(df.isnull().sum())

df_crudo = df.copy()  # guardamos copia cruda para comparar antes/después

# -----------------------------------------------------------------------
# PASO 1: NORMALIZAR NOMBRES DE COLUMNAS
# -----------------------------------------------------------------------
df = df.rename(columns={'time stamp': 'timestamp_ingesta'})

# -----------------------------------------------------------------------
# PASO 2: COLUMNA "timestamp_ingesta" - FORMATO DE FECHA/HORA INCONSISTENTE
# -----------------------------------------------------------------------
print("\nValores únicos de timestamp_ingesta (con minutos inválidos):")
print(df['timestamp_ingesta'].unique())
df = df.drop(columns=['timestamp_ingesta'])

# -----------------------------------------------------------------------
# PASO 3: COLUMNA "fecha_hora" - PARSEO Y CORRECCIÓN DE AÑOS CORRUPTOS
# -----------------------------------------------------------------------
df['fecha_hora'] = pd.to_datetime(df['fecha_hora'], format='%d/%m/%Y %H:%M', errors='coerce')

anios_malos = df['fecha_hora'].dt.year.isin([2035, 2045])
print(f"\nRegistros con año corrupto detectados: {anios_malos.sum()}")
df.loc[anios_malos, 'fecha_hora'] = df.loc[anios_malos, 'fecha_hora'].apply(
    lambda d: d.replace(year=2025)
)

# Ordenamos cronológicamente por id_sensor (orden de captura real)
df = df.sort_values('id_sensor').reset_index(drop=True)

# -----------------------------------------------------------------------
# PASO 4: COLUMNA "maquina_id" - CATEGORÍAS MAL ESCRITAS Y FALTANTES
# -----------------------------------------------------------------------
df['maquina_id'] = df['maquina_id'].str.strip().str.upper()
print("\nValores únicos de maquina_id ANTES de corregir:", sorted(df['maquina_id'].dropna().unique()))
df['maquina_id'] = df['maquina_id'].replace({'M04D': 'M04'})
df['maquina_id'] = df['maquina_id'].ffill()
print("Valores únicos de maquina_id DESPUÉS de corregir:", sorted(df['maquina_id'].unique()))
print("Máquinas críticas esperadas: 12 -> encontradas:", df['maquina_id'].nunique())

# -----------------------------------------------------------------------
# PASO 5: VARIABLES NUMÉRICAS - VALORES FUERA DE RANGO FÍSICO / CÓDIGOS DE
# ERROR DE SENSOR Y OUTLIERS EXTREMOS
# -----------------------------------------------------------------------
RANGOS_FISICOS = {
    'temperatura_c':  (0, 150),
    'presion_psi':    (0, 200),
    'vibracion_mm_s': (0, 50),
    'potencia_kw':    (1, 50),
}

resumen_outliers = {}
for col, (lo, hi) in RANGOS_FISICOS.items():
    fuera_rango = ~df[col].between(lo, hi) & df[col].notna()
    resumen_outliers[col] = int(fuera_rango.sum())
    df.loc[fuera_rango, col] = np.nan

print("\nValores fuera de rango físico / códigos de error detectados y puestos en NaN:")
for col, n in resumen_outliers.items():
    print(f"  {col}: {n} valores")

# Imputación por mediana agrupada por máquina (conserva el régimen propio de cada equipo)
for col in RANGOS_FISICOS:
    df[col] = df.groupby('maquina_id')[col].transform(lambda s: s.fillna(s.median()))

print("\nValores nulos en variables numéricas DESPUÉS de imputar:")
print(df[list(RANGOS_FISICOS)].isnull().sum())

# -----------------------------------------------------------------------
# PASO 6: OUTLIERS ESTADÍSTICOS RESIDUALES (IQR GLOBAL)
# -----------------------------------------------------------------------
def capar_iqr_global(df, col, factor=1.5):
    serie = df[col]
    q1, q3 = serie.quantile(0.25), serie.quantile(0.75)
    iqr = q3 - q1
    lim_inf, lim_sup = q1 - factor*iqr, q3 + factor*iqr
    atipicos = (serie < lim_inf) | (serie > lim_sup)
    df.loc[atipicos & (serie > lim_sup), col] = lim_sup
    df.loc[atipicos & (serie < lim_inf), col] = lim_inf
    return int(atipicos.sum()), round(lim_inf, 2), round(lim_sup, 2)

print("\nOutliers estadísticos (IQR global, factor 1.5) capados:")
for col in RANGOS_FISICOS:
    n, li, ls = capar_iqr_global(df, col)
    print(f"  {col}: {n} valores capados (límites válidos: [{li}, {ls}])")

# -----------------------------------------------------------------------
# PASO 7: COLUMNA "estado_operativo" - ESTANDARIZACIÓN DE TEXTO
# -----------------------------------------------------------------------
df['estado_operativo'] = df['estado_operativo'].str.strip().str.upper()

# -----------------------------------------------------------------------
# PASO 8: COLUMNA "tecnico_responsable" - VALORES BASURA/PLACEHOLDER Y
# FALTANTES
# -----------------------------------------------------------------------
VALORES_BASURA = ['zzzzzzzz', 'N/A', 'n/a', 'NA', '']
df['tecnico_responsable'] = df['tecnico_responsable'].replace(VALORES_BASURA, np.nan)

mapa_tecnico = df.dropna(subset=['tecnico_responsable']).groupby('maquina_id')['tecnico_responsable'] \
    .agg(lambda s: s.mode()[0])
print("\nMapeo máquina -> técnico responsable (moda):")
print(mapa_tecnico)

faltantes_tecnico = df['tecnico_responsable'].isnull()
df.loc[faltantes_tecnico, 'tecnico_responsable'] = df.loc[faltantes_tecnico, 'maquina_id'].map(mapa_tecnico)

# -----------------------------------------------------------------------
# PASO 9: COLUMNA "lote_produccion" - FORMATO INCONSISTENTE Y FALTANTES
# -----------------------------------------------------------------------
df['lote_produccion'] = df['lote_produccion'].str.strip()
df['lote_produccion'] = df['lote_produccion'].str.replace(r'^LOT[x/]', 'LOT-', regex=True)
print("\nValores únicos de lote_produccion DESPUÉS de normalizar formato:")
print(sorted(df['lote_produccion'].dropna().unique()))

df = df.sort_values(['maquina_id', 'fecha_hora'])
df['lote_produccion'] = df.groupby('maquina_id')['lote_produccion'].ffill().bfill()
df = df.sort_values('id_sensor').reset_index(drop=True)

# -----------------------------------------------------------------------
# PASO 10: COLUMNA "inspectedby" - CATEGORÍA DE BAJA VARIANZA CON FALTANTE
# -----------------------------------------------------------------------
df['inspectedby'] = df['inspectedby'].str.strip().str.lower()
moda_inspectedby = df['inspectedby'].mode()[0]
df['inspectedby'] = df['inspectedby'].fillna(moda_inspectedby)

# -----------------------------------------------------------------------
# PASO 11: DUPLICADOS SEMÁNTICOS (misma máquina, misma fecha_hora aprox.)
# -----------------------------------------------------------------------
df['_bucket_5min'] = df['fecha_hora'].dt.round('5min')
duplicados = df[df.duplicated(subset=['maquina_id', '_bucket_5min'], keep='first')]
print(f"\nDuplicados semánticos encontrados (misma máquina, ventana de 5 min): {len(duplicados)}")
df = df.drop_duplicates(subset=['maquina_id', '_bucket_5min'], keep='first')
df = df.drop(columns=['_bucket_5min'])

# Duplicados exactos de fila completa (chequeo estándar adicional)
exactos = df.duplicated().sum()
print(f"Duplicados exactos de fila completa encontrados: {exactos}")
df = df.drop_duplicates()

# -----------------------------------------------------------------------
# PASO 12: TIPOS DE DATO FINALES
# -----------------------------------------------------------------------
df['maquina_id'] = df['maquina_id'].astype('category')
df['estado_operativo'] = df['estado_operativo'].astype('category')
df['inspectedby'] = df['inspectedby'].astype('category')
df['lote_produccion'] = df['lote_produccion'].astype('category')

# -----------------------------------------------------------------------
# VALIDACIÓN FINAL
# -----------------------------------------------------------------------
print("\n" + "="*70)
print("DIMENSIONES FINALES:", df.shape, " (originales:", df_crudo.shape, ")")
print("="*70)
print("\nValores nulos por columna (DESPUÉS de limpiar):")
print(df.isnull().sum())
print("\nTipos de dato finales:")
print(df.dtypes)
print("\nPrimeras filas del dataset limpio:")
print(df.head())

# -----------------------------------------------------------------------
# GUARDAR DATASET LIMPIO
# -----------------------------------------------------------------------
RUTA_LIMPIO = "sensores_limpios.csv"
df.to_csv(RUTA_LIMPIO, index=False)
print(f"\nDataset limpio guardado en: {RUTA_LIMPIO}")
