import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest

# leggo file CSV come dataframe
df = pd.read_csv("uber.csv")

# creo dataframe riepilogativo
riepilogo = pd.DataFrame({
    "Colonna": df.columns,
    "Tipo": df.dtypes.values,
    "Massimo": [df[col].max() if pd.api.types.is_numeric_dtype(df[col])
                else None for col in df.columns],
    "Minimo": [df[col].min() if pd.api.types.is_numeric_dtype(df[col])
                else None for col in df.columns],
    "LunghezzaMassima": [df[col].astype(str).map(len).max() for col in df.columns],
    "LunghezzaMinima": [df[col].astype(str).map(len).min()for col in df.columns],
    "ValoriDistinti" : df.nunique(),
    "ValoriNulli": df.isnull().sum()
})

print(riepilogo.to_string(index=False))

# gestione val nulli con mediana
# motivo: nella ricerca di outliers è meno sensibile della media, stima + robusta
mediana = df['fare_amount'].median()
df['fare_amount'] = df['fare_amount'].fillna(mediana)

# per la colonna fare_amount individuare la presenza di valori outlier

# utilizzando la distanza cartesiana
# calcolo media e deviaz standard
mean = df['fare_amount'].mean()
std = df['fare_amount'].std()

# distanza: |valore - media|
df['distanza'] = abs(df['fare_amount'] - mean)

# soglia: K * std
soglia = 2 * std

df['is_outlier'] = df['distanza'] > soglia

print(df[['fare_amount', 'distanza', 'is_outlier']])


# utilizzando la IsolationForest
model= IsolationForest(contamination = 0.05, random_state = 42)

# allenamento modello
model.fit(df[['fare_amount']])

# previsione risultato
df['is_outlier'] = model.predict(df[['fare_amount']])

# interpretazione risultato in booleano
df['is_outlier'] = df['is_outlier'] == -1

# calcolo punteggio di anomalia
# per capire quanto è anomalo (non piu solo si o no)
df['anomaly_score'] = model.decision_function(df[['fare_amount']])

print(df[['fare_amount', 'anomaly_score', 'is_outlier']])