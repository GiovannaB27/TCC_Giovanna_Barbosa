# -*- coding: utf-8 -*-
"""
Created on Sat May 31 22:28:36 2025

@author: giova

"""

###Informações preliminares###
#Merco disponibilizou os dados em 24/02/2025
#FGV disponibilizou os dados em 20/08/2025 "https://petronoticias.com.br/anuario-integridade-esg-destaca-as-principais-acoes-de-sustentabilidade-da-industria-de-oleo-e-gas/"
#Merco disponibilizou os dados em 26/06/2024
#FGV disponibilizou os dados em 18/10/2024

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
start_date = "2025-02-24"
end_date = "2025-02-26"

# Baixa os dados
data_Merco_2025 = yf.download(tickers, start=start_date, end=end_date)

# Exibe apenas o preço de fechamento
close_prices_Merco = data_Merco_2025['Close']
close_prices_Merco_2025 = close_prices_Merco.T

# Período desejado
start_date = "2024-06-26"
end_date = "2024-06-28"

# Baixa os dados
data_Merco_2024 = yf.download(tickers, start=start_date, end=end_date)

# Exibe apenas o preço de fechamento
close_prices_Merco = data_Merco_2024['Close']
#Transpondo o dataframe
close_prices_Merco_2024 = close_prices_Merco.T

#Unificando os dataframes
close_prices_Merco = pd.merge(close_prices_Merco_2025, close_prices_Merco_2024, on='Ticker', how='inner')



# Salva em CSV
#close_prices_FGV.to_csv("precos_acoes_FGV.csv")

# In[3]: Importação das notas ESG

# Notas ESG
notas_Merco_2025 = pd.read_excel('Notas_ESG_Merco_2025.xlsx')
notas_Merco_2024 = pd.read_excel('Notas_ESG_Merco_2024.xlsx')


# In[4]: Tratando os dados


#Renomeando as colunas
close_prices_Merco.columns = close_prices_Merco.columns.astype(str)
close_prices_Merco.columns = close_prices_Merco.columns.str.replace(" 00:00:00", "", regex=False)
close_prices_Merco.rename(columns={
    '2025-02-24': '24/02/2025',
    '2025-02-25': '25/02/2025',
    '2024-06-26': '26/06/2024',
    '2024-06-27': '27/06/2024'}, inplace=True)


#Selecionando apenas os dados dentro do escopo
notas_Merco_escopo_2025 = notas_Merco_2025[notas_Merco_2025['Ticker'] != "Fora do escopo"]
notas_Merco_escopo_2024 = notas_Merco_2024[notas_Merco_2024['Ticker'] != "Fora do escopo"]

#Renomeando as colunas
notas_Merco_escopo_2025.columns = notas_Merco_escopo_2025.columns.astype(str)
notas_Merco_escopo_2025.rename(columns={
    'Pontuação': 'Pontuação_2025'}, inplace=True)

notas_Merco_escopo_2024.columns = notas_Merco_escopo_2024.columns.astype(str)
notas_Merco_escopo_2024.rename(columns={
    'Pontuação': 'Pontuação_2024'}, inplace=True)

#Unificando os dataframes
notas_prices_Merco_2025 = pd.merge(notas_Merco_escopo_2025, close_prices_Merco, on='Ticker', how='left')
#notas_prices_FGV_2024 = pd.merge(notas_FGV_escopo_2024, close_prices_FGV, on='Ticker', how='left')
notas_prices_Merco = pd.merge(notas_prices_Merco_2025, notas_Merco_escopo_2024, on='Ticker', how='inner')


#Removendo NaN - Ações que não tiveram movimentação ou não foram encontradas
notas_prices_Merco = notas_prices_Merco.dropna()

#Gerando a variação do preço das ações

notas_prices_Merco['variacao_acoes_1dia'] = ((notas_prices_Merco['24/02/2025'] / notas_prices_Merco['26/06/2024'] - 1) * 100)
notas_prices_Merco['variacao_acoes_2dia'] = ((notas_prices_Merco['25/02/2025'] / notas_prices_Merco['27/06/2024'] - 1) * 100)

#Análise Descritiva

descritiva_Merco = notas_prices_Merco.describe()

descritiva_Merco.to_excel('descritiva_Merco.xlsx', index=True)


#Renomeando as colunas de posição
notas_prices_Merco.rename(columns={
    'Posição_x': 'Posição_2025',
    'Posição_y': 'Posição_2024',
    'Empresa_x': 'Empresa'}, inplace=True)

notas_prices_Merco.drop('Empresa_y', axis=1,  inplace=True)

#Gerando a variação da posição das empresas no ranking
notas_prices_Merco['Posição_2025'] = notas_prices_Merco['Posição_2025'].astype(int)
notas_prices_Merco['Posição_2024'] = notas_prices_Merco['Posição_2024'].astype(int)


notas_prices_Merco['variacao_posicao'] = notas_prices_Merco['Posição_2025']- notas_prices_Merco['Posição_2024']

#Se der 0 a posição da empresa se manteve
#Se der <0 a posição da empresa subiu
#Se der >0 a posição da empresa caiu

# In[5]: Matriz de correlações 

correlation_matrix_Merco = notas_prices_Merco.iloc[:,10:14].corr()
correlation_matrix_Merco


# In[6]: Mapa de calor com as correlações entre todas as variáveis quantitativas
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
modelo1_Merco = sm.OLS.from_formula('variacao_acoes_1dia ~ variacao_posicao', notas_prices_Merco).fit()

# Observação dos parâmetros resultantes da estimação
modelo1_Merco.summary()

# Estimação do primeiro modelo FGV (variação_ações)
modelo2_Merco = sm.OLS.from_formula('variacao_acoes_2dia ~ variacao_posicao', notas_prices_Merco).fit()

# Observação dos parâmetros resultantes da estimação
modelo2_Merco.summary()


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
teste_sf_Merco1 = shapiro_francia(modelo1_Merco.resid) #criação do objeto 'teste_sf'
teste_sf_Merco1 = teste_sf_Merco1.items() #retorna o grupo de pares de valores-chave no dicionário
method, statistics_W, statistics_z, p = teste_sf_Merco1 #definição dos elementos da lista (tupla)
print('Statistics W=%.5f, p-value=%.6f' % (statistics_W[1], p[1]))
alpha = 0.05 #nível de significância
if p[1] > alpha:
	print('Não se rejeita H0 - Distribuição aderente à normalidade')
else:
	print('Rejeita-se H0 - Distribuição não aderente à normalidade')


# Teste de Shapiro-Francia: interpretação modelo 2
teste_sf_Merco2 = shapiro_francia(modelo2_Merco.resid) #criação do objeto 'teste_sf'
teste_sf_Merco2 = teste_sf_Merco2.items() #retorna o grupo de pares de valores-chave no dicionário
method, statistics_W, statistics_z, p = teste_sf_Merco2 #definição dos elementos da lista (tupla)
print('Statistics W=%.5f, p-value=%.6f' % (statistics_W[1], p[1]))
alpha = 0.05 #nível de significância
if p[1] > alpha:
	print('Não se rejeita H0 - Distribuição aderente à normalidade')
else:
	print('Rejeita-se H0 - Distribuição não aderente à normalidade')


