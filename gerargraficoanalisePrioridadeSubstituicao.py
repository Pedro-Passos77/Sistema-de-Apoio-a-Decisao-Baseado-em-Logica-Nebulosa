import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import logging

sns.set_theme(style="whitegrid")
plt.rcParams['figure.dpi'] = 100


try:
    df_bench = pd.read_csv("dataset_benchmark.csv")
    logging.info("Dataset 'dataset_benchmark.csv' carregado para visualização.")
except FileNotFoundError:
    logging.error("ERRO: dataset_benchmark.csv não encontrado.")
    exit()
except Exception as e:
    logging.error(f"Erro ao carregar dataset_benchmark.csv: {e}")
    exit()

logging.info("Gerando Histograma da Prioridade Calculada...")
plt.figure(figsize=(10, 6))
sns.histplot(df_bench['PrioridadeCalculada'], kde=True, bins=20, color='skyblue')
plt.title('Figura 5: Distribuição da Prioridade de Substituição Calculada (Todas as Instâncias)', fontsize=14)
plt.xlabel('Prioridade Calculada (0-10)')
plt.ylabel('Contagem de Instâncias')
plt.grid(axis='y', alpha=0.75)
plt.tight_layout()
plt.savefig("figura5_distribuicao_prioridade_geral.png")
logging.info("Figura 5 salva como 'figura5_distribuicao_prioridade_geral.png'")

logging.info("Gerando Boxplot da Prioridade por Posição e Risco...")


def categorize_role(role):
    if 'CB' in role or 'DF' in role: return 'Defensor'
    if 'MF' in role: return 'Meio-Campo'
    if 'FW' in role: return 'Atacante'
    return 'Outro'

df_bench['PosicaoGrupo'] = df_bench['roleCluster'].apply(categorize_role)
df_plot = df_bench[df_bench['PosicaoGrupo'].isin(['Defensor', 'Meio-Campo', 'Atacante'])]

plt.figure(figsize=(12, 7))
sns.boxplot(data=df_plot, x='PosicaoGrupo', y='PrioridadeCalculada', hue='TemCartaoAmarelo',
            palette={0: "lightblue", 1: "salmon"}, order=['Defensor', 'Meio-Campo', 'Atacante'])
plt.title('Figura 6: Prioridade de Substituição por Posição e Risco (Cartão Amarelo)', fontsize=14)
plt.xlabel('Grupo de Posição Tática')
plt.ylabel('Prioridade Calculada (0-10)')
plt.legend(title='Tem Cartão?', labels=['Não (0)', 'Sim (1)'])
plt.grid(axis='y', alpha=0.75)
plt.tight_layout()
plt.savefig("figura6_boxplot_posicao_risco.png")
logging.info("Figura 6 salva como 'figura6_boxplot_posicao_risco.png'")


logging.info("Geração de gráficos para a seção de Resultados concluída.")