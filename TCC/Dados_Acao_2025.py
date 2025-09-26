# -*- coding: utf-8 -*-
"""
Created on Sat May 31 22:28:36 2025

@author: giova

"""

###Informações preliminares###
#Merco disponibilizou os dados em 24/02/2025
#FGV disponibilizou os dados em 20/08/2025 "https://petronoticias.com.br/anuario-integridade-esg-destaca-as-principais-acoes-de-sustentabilidade-da-industria-de-oleo-e-gas/"


# In[1]: Importação dos pacotes
"""!pip install yfinance
!pip install pandas
!pip install numpy
!pip install -U seaborn
!pip install matplotlib
!pip install plotly
!pip install scipy
!pip install statsmodels
!pip install scikit-learn
!pip install pingouin
!pip install statstests
"""
import yfinance as yf
import pandas as pd # manipulação de dados em formato de dataframe
import numpy as np # operações matemáticas
import seaborn as sns # visualização gráfica
import matplotlib.pyplot as plt # visualização gráfica
import plotly.graph_objects as go # gráficos 3D
from scipy.stats import pearsonr # correlações de Pearson
import statsmodels.api as sm # estimação de modelos
from statsmodels.iolib.summary2 import summary_col # comparação entre modelos
from sklearn.preprocessing import LabelEncoder # transformação de dados
import pingouin as pg # outro modo para obtenção de matrizes de correlações
from statstests.process import stepwise # procedimento Stepwise
from statstests.tests import shapiro_francia # teste de Shapiro-Francia
from scipy.stats import boxcox # transformação de Box-Cox
from scipy.stats import norm # para plotagem da curva normal
from scipy import stats # utilizado na definição da função 'breusch_pagan_test'


# In[1.1]: MODELO CORRELACIONANDO A VARIAÇÃO DAS AÇÕES COM AS NOTAS ESG
# In[2]: Importação do preço das ações
# Lista de tickers (ações brasileiras com ".SA")
tickers = pd.read_excel('Tickers_Ações.xlsx')
tickers = tickers['Ticker'].tolist()

# Período desejado
start_date = "2025-08-19"
end_date = "2025-08-22"

# Baixa os dados
data_FGV = yf.download(tickers, start=start_date, end=end_date)

# Exibe apenas o preço de fechamento
close_prices_FGV = data_FGV['Close']
#Transpondo o dataframe
close_prices_FGV = close_prices_FGV.T

# Salva em CSV
#close_prices_FGV.to_csv("precos_acoes_FGV.csv")


# Período desejado

start_date = "2025-02-21"
end_date = "2025-02-26"

# Baixa os dados
data_Merco = yf.download(tickers, start=start_date, end=end_date)

# Exibe apenas o preço de fechamento
close_prices_Merco = data_Merco['Close']
#Transpondo o dataframe
close_prices_Merco = close_prices_Merco.T

# Salva em CSV
#close_prices_Merco.to_csv("precos_acoes_Merco.csv")

# In[3]: Importação das notas ESG

# Notas ESG
notas_FGV = pd.read_excel('Notas_ESG_FGV_2025.xlsx')
notas_Merco = pd.read_excel('Notas_ESG_Merco_2025.xlsx')


# In[4]: Tratando os dados

# Características das variáveis do dataset
notas_FGV.info()
notas_Merco.info()
close_prices_FGV.info()
close_prices_Merco.info()

#Converter object em float - Os dados estavam em dezena mas para comparação com Merco estão em milhares também
#notas_FGV['Pontuação'] = notas_FGV['Pontuação'].str.replace(',', '')  # remove vírgulas
#notas_FGV['Pontuação'] = notas_FGV['Pontuação'].astype(float)
# Verifique os tipos
#print(notas_FGV.dtypes)

# Estatísticas univariadas
notas_FGV.describe()
notas_Merco.describe()
close_prices_FGV.describe()
close_prices_Merco.describe()

#Renomeando as colunas
close_prices_FGV.columns = close_prices_FGV.columns.astype(str)
close_prices_FGV.rename(columns={
    '2025-08-19': '19/08/2025',
    '2025-08-20': '20/08/2025',
    '2025-08-21': '21/08/2025'}, inplace=True)

close_prices_Merco.columns = close_prices_Merco.columns.astype(str)
close_prices_Merco.rename(columns={
    '2025-02-21': '21/02/2025',
    '2025-02-24': '24/02/2025',
    '2025-02-25': '25/02/2025'}, inplace=True)


#Selecionando apenas os dados dentro do escopo
notas_FGV_escopo = notas_FGV[notas_FGV['Ticker'] != "Fora do escopo"]
notas_Merco_escopo = notas_Merco[notas_Merco['Ticker'] != "Fora do escopo"]

#Unificando os dataframes
notas_prices_FGV = pd.merge(notas_FGV_escopo, close_prices_FGV, on='Ticker', how='left')
notas_prices_Merco = pd.merge(notas_Merco_escopo, close_prices_Merco, on='Ticker', how='left')

#Removendo NaN - Ações que não tiveram movimentação ou não foram encontradas
notas_prices_FGV = notas_prices_FGV.dropna()
notas_prices_Merco = notas_prices_Merco.dropna()


#Gerando a variação do preço das ações
colunas_acoes_FGV = ['19/08/2025', '20/08/2025','21/08/2025']
colunas_acoes_Merco = ['21/02/2025', '24/02/2025','25/02/2025']

#Gerando a variação do preço das ações
notas_prices_FGV['variacao_acoes'] = notas_prices_FGV[colunas_acoes_FGV].pct_change(axis=1, periods=2).iloc[:, -1] * 100
notas_prices_Merco['variacao_acoes'] = notas_prices_Merco[colunas_acoes_Merco].pct_change(axis=1, periods=2).iloc[:, -1] * 100

notas_prices_FGV.to_excel('notas_prices_FGV_2025.xlsx', index=True)
notas_prices_Merco.to_excel('notas_prices_Merco_2025.xlsx', index=True)

#Análise Descritiva Novamente

descritiva_FGV = notas_prices_FGV.describe()
descritiva_Merco = notas_prices_Merco.describe()

descritiva_FGV.to_excel('descritiva_FGV_2025.xlsx', index=True)
descritiva_Merco.to_excel('descritiva_Merco_2025.xlsx', index=True)


# In[5]: Matriz de correlações 

correlation_matrix_FGV = notas_prices_FGV.iloc[:,3:8].corr()
correlation_matrix_FGV

correlation_matrix_Merco = notas_prices_Merco.iloc[:,3:8].corr()
correlation_matrix_Merco

# In[6]: Mapa de calor com as correlações entre todas as variáveis quantitativas
plt.figure(figsize=(20, 15))
heatmap = sns.heatmap(correlation_matrix_FGV, annot=True, fmt=".4f",
                      cmap=plt.cm.viridis_r,
                      annot_kws={'size': 25}, vmin=-1, vmax=1)
heatmap.set_xticklabels(heatmap.get_xticklabels(), fontsize=17)
heatmap.set_yticklabels(heatmap.get_yticklabels(), fontsize=17)
cbar = heatmap.collections[0].colorbar
cbar.ax.tick_params(labelsize=17)
plt.show()

plt.figure(figsize=(20, 15))
heatmap = sns.heatmap(correlation_matrix_Merco, annot=True, fmt=".4f",
                      cmap=plt.cm.viridis_r,
                      annot_kws={'size': 25}, vmin=-1, vmax=1)
heatmap.set_xticklabels(heatmap.get_xticklabels(), fontsize=17)
heatmap.set_yticklabels(heatmap.get_yticklabels(), fontsize=17)
cbar = heatmap.collections[0].colorbar
cbar.ax.tick_params(labelsize=17)
plt.show()

# In[7]: Estimação do modelo de regressão linear simples

# Estimação do primeiro modelo FGV (variação_ações)
modelo_FGV = sm.OLS.from_formula('variacao_acoes ~ Pontuação', notas_prices_FGV).fit()

# Observação dos parâmetros resultantes da estimação
modelo_FGV.summary()

# Estimação do primeiro modelo Merco (variação_ações)
modelo_Merco = sm.OLS.from_formula('variacao_acoes ~ Pontuação', notas_prices_Merco).fit()

# Observação dos parâmetros resultantes da estimação
modelo_Merco.summary()

# In[8]: Teste de verificação da aderência dos resíduos à normalidade

# Teste de Shapiro-Wilk (n < 30)
# from scipy.stats import shapiro
# shapiro(modelo_linear.resid)

# Teste de Shapiro-Francia (n >= 30)
# Carregamento da função 'shapiro_francia' do pacote 'statstests.tests'
# Autores do pacote: Luiz Paulo Fávero e Helder Prado Santos
# https://stats-tests.github.io/statstests/

from statstests.tests import shapiro_francia

# Teste de Shapiro-Francia: interpretação modelo 1
teste_sf_FGV = shapiro_francia(modelo_FGV.resid) #criação do objeto 'teste_sf'
teste_sf_FGV = teste_sf_FGV.items() #retorna o grupo de pares de valores-chave no dicionário
method, statistics_W, statistics_z, p = teste_sf_FGV #definição dos elementos da lista (tupla)
print('Statistics W=%.5f, p-value=%.6f' % (statistics_W[1], p[1]))
alpha = 0.05 #nível de significância
if p[1] > alpha:
	print('Não se rejeita H0 - Distribuição aderente à normalidade')
else:
	print('Rejeita-se H0 - Distribuição não aderente à normalidade')


# Teste de Shapiro-Francia: interpretação modelo 2
teste_sf_Merco = shapiro_francia(modelo_Merco.resid) #criação do objeto 'teste_sf'
teste_sf_Merco = teste_sf_Merco.items() #retorna o grupo de pares de valores-chave no dicionário
method, statistics_W, statistics_z, p = teste_sf_Merco #definição dos elementos da lista (tupla)
print('Statistics W=%.5f, p-value=%.6f' % (statistics_W[1], p[1]))
alpha = 0.05 #nível de significância
if p[1] > alpha:
	print('Não se rejeita H0 - Distribuição aderente à normalidade')
else:
	print('Rejeita-se H0 - Distribuição não aderente à normalidade')


# In[9]: Divisão dos grupos pelas notas por não ter normalidade nos dados
#Pela variação da média

grupo_1_FGV = notas_prices_FGV[notas_prices_FGV['Pontuação']>=400]
grupo_2_FGV = notas_prices_FGV[(notas_prices_FGV['Pontuação'] > 300) &(notas_prices_FGV['Pontuação'] < 400)]
grupo_3_FGV = notas_prices_FGV[notas_prices_FGV['Pontuação']<300]

grupo_1_FGV['Media'] = grupo_1_FGV[['19/08/2025','20/08/2025','21/08/2025']].mean(axis=1)
grupo_2_FGV['Media'] = grupo_2_FGV[['19/08/2025','20/08/2025','21/08/2025']].mean(axis=1)
grupo_3_FGV['Media'] = grupo_3_FGV[['19/08/2025','20/08/2025','21/08/2025']].mean(axis=1)

media_1_FGV = grupo_1_FGV['Media']
media_2_FGV = grupo_2_FGV['Media']
media_3_FGV = grupo_3_FGV['Media']

grupo_1_Merco = notas_prices_Merco[notas_prices_Merco['Pontuação']>=6000]
grupo_2_Merco = notas_prices_Merco[(notas_prices_Merco['Pontuação'] > 5000) &(notas_prices_Merco['Pontuação'] < 6000)]
grupo_3_Merco = notas_prices_Merco[notas_prices_Merco['Pontuação']<5000]

grupo_1_Merco['Media'] = grupo_1_Merco[['21/02/2025','24/02/2025','25/02/2025']].mean(axis=1)
grupo_2_Merco['Media'] = grupo_2_Merco[['21/02/2025','24/02/2025','25/02/2025']].mean(axis=1)
grupo_3_Merco['Media'] = grupo_3_Merco[['21/02/2025','24/02/2025','25/02/2025']].mean(axis=1)

media_1_Merco = grupo_1_Merco['Media']
media_2_Merco = grupo_2_Merco['Media']
media_3_Merco = grupo_3_Merco['Media']

                               
# In[9]: Teste de Kruskal Grupos de Média

#FGV
from scipy.stats import kruskal

# Aplicando o teste de Kruskal-Wallis
stat, p = kruskal(media_1_FGV, media_2_FGV, media_3_FGV)

print(f'Estatística H = {stat:.4f}')
print(f'p-valor = {p:.4f}')

if p < 0.05:
    print("Diferenças significativas entre os grupos.")
else:
    print("Nenhuma diferença significativa entre os grupos.")
    
#Merco
from scipy.stats import kruskal

# Aplicando o teste de Kruskal-Wallis
stat, p = kruskal(media_1_Merco, media_2_Merco, media_3_Merco)

print(f'Estatística H = {stat:.4f}')
print(f'p-valor = {p:.4f}')

if p < 0.05:
    print("Diferenças significativas entre os grupos.")
else:
    print("Nenhuma diferença significativa entre os grupos.")
    
# In[10]: Divisão dos grupos pelas notas por não ter normalidade nos dados
#Pela variação do preço das ações

grupovar_1_FGV = notas_prices_FGV[notas_prices_FGV['Pontuação']>=400]
grupovar_2_FGV = notas_prices_FGV[(notas_prices_FGV['Pontuação'] > 300) &(notas_prices_FGV['Pontuação'] < 400)]
grupovar_3_FGV = notas_prices_FGV[notas_prices_FGV['Pontuação']<300]

variacao_1_FGV = grupovar_1_FGV['variacao_acoes']
variacao_2_FGV = grupovar_2_FGV['variacao_acoes']
variacao_3_FGV = grupovar_3_FGV['variacao_acoes']

grupovar_1_Merco = notas_prices_Merco[notas_prices_Merco['Pontuação']>=6000]
grupovar_2_Merco = notas_prices_Merco[(notas_prices_Merco['Pontuação'] > 5000) &(notas_prices_Merco['Pontuação'] < 6000)]
grupovar_3_Merco = notas_prices_Merco[notas_prices_Merco['Pontuação']<5000]

variacao_1_Merco = grupovar_1_Merco['variacao_acoes']
variacao_2_Merco = grupovar_2_Merco['variacao_acoes']
variacao_3_Merco = grupovar_3_Merco['variacao_acoes']

                            
# In[9]: Teste de Kruskal Grupos com as variações das ações

#FGV
from scipy.stats import kruskal

# Aplicando o teste de Kruskal-Wallis
stat, p = kruskal(variacao_1_FGV, variacao_2_FGV, variacao_3_FGV)

print(f'Estatística H = {stat:.4f}')
print(f'p-valor = {p:.4f}')

if p < 0.05:
    print("Diferenças significativas entre os grupos.")
else:
    print("Nenhuma diferença significativa entre os grupos.")

#Merco
from scipy.stats import kruskal

# Aplicando o teste de Kruskal-Wallis
stat, p = kruskal(variacao_1_Merco, variacao_2_Merco, variacao_3_Merco)

print(f'Estatística H = {stat:.4f}')
print(f'p-valor = {p:.4f}')

if p < 0.05:
    print("Diferenças significativas entre os grupos.")
else:
    print("Nenhuma diferença significativa entre os grupos.")