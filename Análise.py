import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import logging


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
sns.set_theme(style="whitegrid")
plt.rcParams['figure.dpi'] = 100 


DATASET_FILE = "dataset_final_para_fuzzy.csv"
TOP_N_ROLES = 15 

def load_data(filepath):
    """Carrega o dataset com tratamento de erro."""
    try:
        df = pd.read_csv(filepath)
        logging.info(f"Dataset '{filepath}' carregado com sucesso: {df.shape[0]} linhas e {df.shape[1]} colunas.")
        return df
    except FileNotFoundError:
        logging.error(f"ERRO CRÍTICO: Arquivo '{filepath}' não encontrado. Verifique o caminho.")
        return None
    except Exception as e:
        logging.error(f"Erro ao carregar o dataset: {e}")
        return None

def main_analysis(df):
    """Executa a análise exploratória completa."""
    
    
    print("\n" + "="*80)
    print("--- 1. VISÃO GERAL E ESTATÍSTICAS BÁSICAS ---")
    print("="*80)
    
    print("\n[INFO] Informações Gerais do DataFrame:")
    df.info()
    
    print("\n[INFO] Verificação de Valores Ausentes (Nulos):")
    print(df.isnull().sum())
    
    print("\n[INFO] Estatísticas Descritivas (Todas as Colunas):")
    
    print(df.describe(include='all').round(3))

    
    print("\n" + "="*80)
    print("--- 2. ANÁLISE UNIVARIADA (VARIÁVEIS DE ENTRADA) ---")
    print("="*80)

    
    print("\n[ANÁLISE] Entrada 1: playerankScore (Desempenho)")
    print(f"Média:   {df['playerankScore'].mean():.4f}")
    print(f"Mediana: {df['playerankScore'].median():.4f}")
    print(f"Skew (Assimetria): {df['playerankScore'].skew():.4f}")
    print(f"Kurtosis (Curtose): {df['playerankScore'].kurt():.4f}")
    
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    sns.histplot(df['playerankScore'], kde=True, bins=50)
    plt.title('FIGURA 1a: Histograma - playerankScore')
    plt.subplot(1, 2, 2)
    sns.boxplot(x=df['playerankScore'])
    plt.title('FIGURA 1b: Boxplot - playerankScore')
    plt.tight_layout()
    plt.savefig("fig1_playerankScore_dist.png")
    logging.info("Figura 1 (playerankScore) salva.")

    
    print("\n[ANÁLISE] Entrada 2: minutesPlayed (Fadiga)")
    print(f"Média:   {df['minutesPlayed'].mean():.2f} minutos")
    print(f"Mediana: {df['minutesPlayed'].median():.2f} minutos")
    print(f"Skew (Assimetria): {df['minutesPlayed'].skew():.4f}")
    print(f"Valores únicos (Top 5): \n{df['minutesPlayed'].value_counts().head(5)}")
    
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    sns.histplot(df['minutesPlayed'], kde=False, bins=30)
    plt.title('FIGURA 2a: Histograma - minutesPlayed')
    plt.subplot(1, 2, 2)
    sns.boxplot(x=df['minutesPlayed'])
    plt.title('FIGURA 2b: Boxplot - minutesPlayed')
    plt.tight_layout()
    plt.savefig("fig2_minutesPlayed_dist.png")
    logging.info("Figura 2 (minutesPlayed) salva.")

    
    print("\n[ANÁLISE] Entrada 3: IdadeDoJogador (Idade)")
    print(f"Média:   {df['IdadeDoJogador'].mean():.2f} anos")
    print(f"Mediana: {df['IdadeDoJogador'].median():.2f} anos")
    print(f"Skew (Assimetria): {df['IdadeDoJogador'].skew():.4f}")
    
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    sns.histplot(df['IdadeDoJogador'], kde=True, bins=30)
    plt.title('FIGURA 3a: Histograma - IdadeDoJogador')
    plt.subplot(1, 2, 2)
    sns.boxplot(x=df['IdadeDoJogador'])
    plt.title('FIGURA 3b: Boxplot - IdadeDoJogador')
    plt.tight_layout()
    plt.savefig("fig3_IdadeDoJogador_dist.png")
    logging.info("Figura 3 (IdadeDoJogador) salva.")

    
    print("\n[ANÁLISE] Entrada 4: TemCartaoAmarelo (Risco)")
    print(df['TemCartaoAmarelo'].value_counts(normalize=True).round(4) * 100)
    
    plt.figure(figsize=(6, 4))
    sns.countplot(x=df['TemCartaoAmarelo'])
    plt.title('FIGURA 4: Contagem - TemCartaoAmarelo')
    plt.gca().set_xticklabels(['Sem Cartão (0)', 'Com Cartão (1)'])
    plt.tight_layout()
    plt.savefig("fig4_TemCartaoAmarelo_dist.png")
    logging.info("Figura 4 (TemCartaoAmarelo) salva.")

    
    print(f"\n[ANÁLISE] Contexto: roleCluster (Top {TOP_N_ROLES} Posições)")
    print(df['roleCluster'].value_counts(normalize=True).head(TOP_N_ROLES).round(4) * 100)
    
    plt.figure(figsize=(12, 7))
    sns.countplot(y=df['roleCluster'], 
                  order=df['roleCluster'].value_counts().iloc[:TOP_N_ROLES].index,
                  palette='viridis')
    plt.title(f'FIGURA 5: Contagem - Top {TOP_N_ROLES} Posições (roleCluster)')
    plt.xlabel('Contagem')
    plt.ylabel('Posição')
    plt.tight_layout()
    plt.savefig("fig5_roleCluster_dist.png")
    logging.info("Figura 5 (roleCluster) salva.")

    
    print("\n" + "="*80)
    print("--- 3. ANÁLISE BIVARIADA (FUNDAMENTAÇÃO DAS REGRAS) ---")
    print("="*80)

    
    print(f"\n[BIVARIADA] Risco (Médio) por Posição (Top {TOP_N_ROLES} mais comuns)")
    df_top_roles = df[df['roleCluster'].isin(df['roleCluster'].value_counts().iloc[:TOP_N_ROLES].index)]
    risk_by_role = df_top_roles.groupby('roleCluster')['TemCartaoAmarelo'].mean().sort_values(ascending=False)
    print(risk_by_role.round(3))
    
    plt.figure(figsize=(12, 7))
    sns.barplot(x=risk_by_role.values, y=risk_by_role.index, palette="Reds_r")
    plt.title(f'FIGURA 6: Risco Médio de Cartão por Posição (Top {TOP_N_ROLES} mais comuns)')
    plt.xlabel('Probabilidade Média de Cartão Amarelo (Risco)')
    plt.ylabel('Posição')
    plt.tight_layout()
    plt.savefig("fig6_risco_por_posicao.png")
    logging.info("Figura 6 (Risco por Posição) salva.")

    
    print("\n[BIVARIADA] Desempenho (playerankScore) vs. Outras Variáveis")
    
    plt.figure(figsize=(18, 6))
    
    
    ax1 = plt.subplot(1, 3, 1)
    sns.regplot(data=df, x='minutesPlayed', y='playerankScore', 
                scatter_kws={'alpha':0.05}, line_kws={'color':'red'})
    plt.title('FIGURA 7a: Desempenho vs. Fadiga')
    
    
    ax2 = plt.subplot(1, 3, 2)
    sns.regplot(data=df, x='IdadeDoJogador', y='playerankScore',
                scatter_kws={'alpha':0.05}, line_kws={'color':'red'})
    plt.title('FIGURA 7b: Desempenho vs. Idade')
    
    
    ax3 = plt.subplot(1, 3, 3)
    sns.boxplot(data=df, x='TemCartaoAmarelo', y='playerankScore')
    plt.title('FIGURA 7c: Desempenho vs. Risco')
    plt.gca().set_xticklabels(['Sem Cartão (0)', 'Com Cartão (1)'])
    
    plt.tight_layout()
    plt.savefig("fig7_desempenho_bivariada.png")
    logging.info("Figura 7 (Relações com Desempenho) salva.")

    
    print("\n[BIVARIADA] Idade vs. Fadiga (Minutos Jogados)")
    plt.figure(figsize=(8, 6))
    sns.regplot(data=df, x='IdadeDoJogador', y='minutesPlayed',
                scatter_kws={'alpha':0.05}, line_kws={'color':'blue'})
    plt.title('FIGURA 8: Idade vs. Minutos Jogados (Fadiga)')
    plt.xlabel('Idade do Jogador')
    plt.ylabel('Minutos Jogados')
    plt.tight_layout()
    plt.savefig("fig8_idade_vs_fadiga.png")
    logging.info("Figura 8 (Idade vs. Fadiga) salva.")


    
    print("\n" + "="*80)
    print("--- 4. ANÁLISE MULTIVARIADA (CORRELAÇÕES) ---")
    print("="*80)

    
    print("\n[MULTIVARIADA] Matriz de Correlação de Spearman (Entradas Numéricas)")
    numeric_cols = ['playerankScore', 'minutesPlayed', 'IdadeDoJogador', 'TemCartaoAmarelo']
    corr_matrix = df[numeric_cols].corr(method='spearman')
    print(corr_matrix.round(3))
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=.5)
    plt.title('FIGURA 9: Matriz de Correlação de Spearman')
    plt.tight_layout()
    plt.savefig("fig9_matriz_correlacao.png")
    logging.info("Figura 9 (Matriz de Correlação) salva.")

    
    print("\n[MULTIVARIADA] Tabela Pivot: Desempenho Médio por Posição e Risco")
    pivot_table = df_top_roles.pivot_table(index='roleCluster', 
                                           columns='TemCartaoAmarelo', 
                                           values='playerankScore', 
                                           aggfunc='mean')
    pivot_table.columns = ['Score (Sem Cartão)', 'Score (Com Cartão)']
    print(pivot_table.sort_values(by='Score (Com Cartão)', ascending=False).round(4))
    
    logging.info("Análise Exploratória de Dados (EDA) CONCLUÍDA.")



if __name__ == "__main__":
    logging.info("Iniciando script de Análise Exploratória de Dados...")
    
    
    dataframe = load_data(DATASET_FILE)
    
    
    if dataframe is not None:
        main_analysis(dataframe)
    else:
        logging.error("Script não pôde ser executado pois o dataset não foi carregado.")