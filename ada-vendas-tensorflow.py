# Projeto: Previsão de Preço de Casas (Regressão)
# Objetivo: Construir um modelo de rede neural simples 
# para prever preços de casas com base em características 
# como tamanho, número de quartos e idade do imóvel.

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Simulando dataset
np.random.seed(42)
X = np.random.rand(100, 3) * [200, 5, 50]  # tamanho, quartos, idade
y = X[:,0]*3000 + X[:,1]*50000 - X[:,2]*1000 + np.random.randn(100)*10000  # preço simulado

# Divisão treino/teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Normalização
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Construção da rede neural
model = Sequential([
    Dense(64, activation='relu', input_shape=(3,)),
    Dense(32, activation='relu'),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])
model.fit(X_train, y_train, epochs=100, batch_size=8, validation_split=0.2)

# Avaliação
loss, mae = model.evaluate(X_test, y_test)
print(f"MAE no teste: {mae:.2f}")
