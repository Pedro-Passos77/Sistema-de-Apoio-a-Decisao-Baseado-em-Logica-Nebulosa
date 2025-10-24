import pandas as pd
import glob
import ast
import logging


logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')


def extract_all_substitutions(match_files_pattern="matches_*.csv"):
    """
    Reads all match CSV files matching the pattern, extracts substitution data
    (playerOut), and returns a single consolidated DataFrame.
    """
    logging.info(f"Procurando arquivos de partida com o padrão: {match_files_pattern}")
    match_files = glob.glob(match_files_pattern)
    if not match_files:
        logging.error("Nenhum arquivo matches_*.csv encontrado no diretório.")
        return pd.DataFrame()

    all_subs_list = []
    total_files = len(match_files)
    logging.info(f"Encontrados {total_files} arquivos de partida para processar...")

    for i, f in enumerate(match_files):
        logging.info(f"Processando arquivo {i+1}/{total_files}: {f}")
        subs_data_file = []
        try:
            
            df_match = pd.read_csv(f, usecols=['wyId', 'team1.formation.substitutions', 'team2.formation.substitutions'])
            df_match.rename(columns={'wyId': 'matchId'}, inplace=True) 

            for index, row in df_match.iterrows():
                match_id = row['matchId']
                for team_col in ['team1.formation.substitutions', 'team2.formation.substitutions']:
                    
                    if pd.notna(row[team_col]) and isinstance(row[team_col], str):
                        try:
                            
                            sub_list = ast.literal_eval(row[team_col])
                            if isinstance(sub_list, list): 
                                for sub in sub_list:
                                    
                                    if isinstance(sub, dict) and 'playerOut' in sub:
                                        try:
                                            
                                            player_id_out_str = str(sub['playerOut']).strip()
                                            if player_id_out_str.lower() != 'null' and player_id_out_str:
                                                player_id_out = int(player_id_out_str)
                                                
                                                subs_data_file.append((match_id, player_id_out))
                                        except (ValueError, TypeError):
                                            logging.debug(f"Skipping invalid playerOut ID in match {match_id}: {sub.get('playerOut')}")
                        except (ValueError, SyntaxError) as e:
                            logging.warning(f"Não foi possível parsear coluna de substituições para match {match_id} em {f}: {e}")
                        except Exception as e:
                             logging.warning(f"Erro inesperado ao parsear substituições para match {match_id} em {f}: {e}")

            
            all_subs_list.extend(list(set(subs_data_file))) 

        except FileNotFoundError:
            logging.error(f"Arquivo não encontrado durante o processamento: {f}")
        except Exception as e:
            logging.error(f"Erro ao processar o arquivo {f}: {e}")

    if not all_subs_list:
        logging.error("Nenhum dado de substituição pôde ser extraído.")
        return pd.DataFrame()


    df_final_subs = pd.DataFrame(all_subs_list, columns=['matchId', 'playerId_out'])


    try:
        df_final_subs['matchId'] = df_final_subs['matchId'].astype(int)
        df_final_subs['playerId_out'] = df_final_subs['playerId_out'].astype(int)
        df_final_subs.drop_duplicates(inplace=True)
        logging.info(f"Extração concluída. Total de {len(df_final_subs)} substituições únicas encontradas.")
    except Exception as e:
        logging.error(f"Erro na conversão de tipos ou remoção de duplicatas: {e}")
        return pd.DataFrame()

    return df_final_subs


if __name__ == "__main__":
    logging.info("Iniciando script para criar dataset de substituições reais...")

    
    df_substituicoes = extract_all_substitutions(match_files_pattern="matches_*.csv")

   
    if not df_substituicoes.empty:
        output_filename = "substituicoes_reais.csv"
        try:
            df_substituicoes.to_csv(output_filename, index=False)
            logging.info(f"Dataset de substituições reais salvo com sucesso como '{output_filename}'.")
        except Exception as e:
            logging.error(f"Erro ao salvar o arquivo '{output_filename}': {e}")
    else:
        logging.warning("Nenhum dado de substituição foi extraído, nenhum arquivo foi salvo.")

    logging.info("--- FIM DO SCRIPT ---")