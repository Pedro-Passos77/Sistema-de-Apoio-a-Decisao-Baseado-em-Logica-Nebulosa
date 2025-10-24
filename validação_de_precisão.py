import pandas as pd
import numpy as np
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu 


logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
sns.set_theme(style="whitegrid")
plt.rcParams['figure.dpi'] = 100


def validate_priority_comparison(benchmark_file="dataset_benchmark.csv",
                                 subs_file="substituicoes_reais.csv"):
    """
    Valida o sistema comparando a distribuição da PrioridadeCalculada
    entre jogadores substituídos e não substituídos.

    Args:
        benchmark_file (str): Path to the benchmark CSV with PrioridadeCalculada.
        subs_file (str): Path to the CSV containing actual substitutions
                         (matchId, playerId_out).
    """
    
    try:
        df_bench = pd.read_csv(benchmark_file)
        logging.info(f"'{benchmark_file}' carregado ({len(df_bench)} linhas).")
        df_bench['playerId'] = df_bench['playerId'].astype(int)
        df_bench['matchId'] = df_bench['matchId'].astype(int)
    except FileNotFoundError:
        logging.error(f"ERRO CRÍTICO: '{benchmark_file}' não encontrado.")
        return
    except Exception as e:
        logging.error(f"Erro ao carregar '{benchmark_file}': {e}")
        return

    
    try:
        df_all_subs = pd.read_csv(subs_file)
        logging.info(f"'{subs_file}' carregado ({len(df_all_subs)} linhas).")
        df_all_subs['playerId_out'] = df_all_subs['playerId_out'].astype(int)
        df_all_subs['matchId'] = df_all_subs['matchId'].astype(int)
    except FileNotFoundError:
        logging.error(f"ERRO CRÍTICO: '{subs_file}' não encontrado.")
        return
    except Exception as e:
        logging.error(f"Erro ao carregar '{subs_file}': {e}")
        return

    
    logging.info("Juntando dados do benchmark com substituições reais...")
    df_subs_renamed = df_all_subs.rename(columns={'playerId_out': 'playerId'})
    df_merged = pd.merge(
        df_bench,
        df_subs_renamed,
        on=['matchId', 'playerId'],
        how='left',
        indicator=True
    )
    
    df_merged['FoiSubstituido'] = np.where(df_merged['_merge'] == 'both', 1, 0)
    df_merged.drop(columns=['_merge'], inplace=True) 
    logging.info("Coluna 'FoiSubstituido' criada.")

    
    initial_rows = len(df_merged)
    df_merged.dropna(subset=['PrioridadeCalculada'], inplace=True)
    if len(df_merged) < initial_rows:
        logging.warning(f"{initial_rows - len(df_merged)} linhas com PrioridadeCalculada NaN foram removidas.")


    
    print("\n" + "="*60)
    print("--- RESULTADOS DA VALIDAÇÃO COMPARATIVA ---")
    print("="*60)

    
    print("\nEstatísticas Descritivas da 'PrioridadeCalculada' por Grupo:")
    grouped_stats = df_merged.groupby('FoiSubstituido')['PrioridadeCalculada'].describe()
    print(grouped_stats)

    
    mean_sub = grouped_stats.loc[1, 'mean'] if 1 in grouped_stats.index else np.nan
    mean_nosub = grouped_stats.loc[0, 'mean'] if 0 in grouped_stats.index else np.nan
    median_sub = grouped_stats.loc[1, '50%'] if 1 in grouped_stats.index else np.nan
    median_nosub = grouped_stats.loc[0, '50%'] if 0 in grouped_stats.index else np.nan

    print("\nResumo Comparativo:")
    print(f"- Prioridade Média (Substituídos):   {mean_sub:.4f}")
    print(f"- Prioridade Média (Não Substituídos): {mean_nosub:.4f}")
    print(f"- Prioridade Mediana (Substituídos):  {median_sub:.4f}")
    print(f"- Prioridade Mediana (Não Substituídos):{median_nosub:.4f}")
    print("-" * 60)

   
    logging.info("Gerando gráficos comparativos...")

   
    plt.figure(figsize=(12, 7))
    hist_plot = sns.histplot(data=df_merged, x='PrioridadeCalculada', hue='FoiSubstituido',
                             kde=True, stat="density", common_norm=False,
                             palette={0: "lightblue", 1: "salmon"})
    plt.title('Figura 7: Distribuição da Prioridade Calculada (Substituídos vs. Não Substituídos)')
    plt.xlabel('Prioridade Calculada (0-10)')
    plt.ylabel('Densidade')

    
    legend = hist_plot.get_legend()
    if legend:
        
        handles = legend.legend_handles 
        
        labels = ['Azul Claro (Não Substituído)', 'Salmão (Substituído)']
        plt.legend(handles=handles, labels=labels, title='Grupo:')
    

    plt.grid(axis='y', alpha=0.75)
    plt.tight_layout()
    plt.savefig("figura7_comparacao_substituicao_hist.png")
    logging.info("Figura 7 (Histograma Comparativo) salva com legenda corrigida.")

    
    plt.figure(figsize=(8, 6))
    sns.boxplot(data=df_merged, x='FoiSubstituido', y='PrioridadeCalculada',
                palette={0: "lightblue", 1: "salmon"})
    plt.title('Figura 8: Comparação Boxplot da Prioridade Calculada')
    plt.xlabel('Foi Realmente Substituído?')
    plt.xticks([0, 1], ['Não (0)', 'Sim (1)'])
    plt.ylabel('Prioridade Calculada (0-10)')
    plt.grid(axis='y', alpha=0.75)
    plt.tight_layout()
    plt.savefig("figura8_comparacao_substituicao_box.png")
    logging.info("Figura 8 (Boxplot Comparativo) salva.")
    plt.show()

    
    logging.info("Realizando teste Mann-Whitney U para significância estatística...")
    group_sub = df_merged[df_merged['FoiSubstituido'] == 1]['PrioridadeCalculada']
    group_nosub = df_merged[df_merged['FoiSubstituido'] == 0]['PrioridadeCalculada']

    if not group_sub.empty and not group_nosub.empty:
        try:
            stat, p_value = mannwhitneyu(group_sub, group_nosub, alternative='greater')
            print("\nTeste Mann-Whitney U (Hipótese: Prioridade dos Substituídos > Não Substituídos):")
            print(f"- Estatística U: {stat:.2f}")
            print(f"- P-valor: {p_value:.3e}") 
            if p_value < 0.05:
                print("- Conclusão: A diferença nas distribuições é estatisticamente significativa (p < 0.05).")
            else:
                print("- Conclusão: Não há evidência estatística suficiente para afirmar que as prioridades dos substituídos são maiores (p >= 0.05).")
        except ValueError as ve:
             logging.warning(f"Não foi possível realizar o teste Mann-Whitney U: {ve}") 
        except Exception as e:
            logging.error(f"Erro ao realizar o teste Mann-Whitney U: {e}")

    print("="*60)


if __name__ == "__main__":
    logging.info("Iniciando script de validação comparativa...")
    validate_priority_comparison(benchmark_file="dataset_benchmark.csv",
                                 subs_file="substituicoes_reais.csv")
    logging.info("\n--- FIM DO SCRIPT DE VALIDAÇÃO COMPARATIVA ---")