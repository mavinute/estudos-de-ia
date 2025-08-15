# Projeto: Análise Exploratória de Dados – Dataset de Vendas
# Objetivo
# Ler um dataset real ou simulado de vendas.
# Realizar análise descritiva e estatística.
# Detectar padrões, outliers e correlações.
# Visualizar dados com gráficos para insights de negócio.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Ler dados
df = pd.read_csv("vendas.csv", parse_dates=["Data"])
print("Primeiras linhas:")
print(df.head())

# 2. Informações gerais
print("\nInformações do dataset:")
print(df.info())

print("\nValores nulos por coluna:")
print(df.isnull().sum())

# 3. Estatísticas descritivas
print("\nEstatísticas numéricas:")
print(df.describe())

# 4. Criar coluna de receita total
df["Receita_Total"] = df["Quantidade"] * df["Preco_Unitario"]

# 5. Distribuição de vendas por produto
plt.figure(figsize=(8,5))
sns.barplot(x="Produto", y="Receita_Total", data=df, estimator=np.sum)
plt.title("Receita Total por Produto")
plt.ylabel("Receita (R$)")
plt.xticks(rotation=45)
plt.show()

# 6. Correlação entre quantidade e preço unitário
plt.figure(figsize=(6,4))
sns.scatterplot(x="Quantidade", y="Preco_Unitario", data=df, hue="Produto")
plt.title("Quantidade vs Preço Unitário")
plt.show()

# 7. Boxplot para detectar outliers
plt.figure(figsize=(6,4))
sns.boxplot(x="Produto", y="Receita_Total", data=df)
plt.title("Boxplot da Receita Total por Produto")
plt.xticks(rotation=45)
plt.show()

# 8. Estatísticas agrupadas
resumo_vendedor = df.groupby("Vendedor")[["Quantidade","Receita_Total"]].sum()
print("\nResumo por vendedor:")
print(resumo_vendedor)
