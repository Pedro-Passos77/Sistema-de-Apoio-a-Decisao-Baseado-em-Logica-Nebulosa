import pandas as pd
import glob
import logging
from datetime import datetime


logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


YELLOW_CARD_TAG_ID = '1702' 


PLAYERANK_COLS = ['matchId', 'playerId', 'playerankScore', 'minutesPlayed', 'roleCluster']
PLAYERS_COLS = ['wyId', 'birthDate']
MATCHES_COLS = ['wyId', 'date']
EVENTS_COLS = ['matchId', 'playerId', 'tags']



def load_core_data(filename="playerank.csv"):
    """Carrega os dados centrais de desempenho e fadiga."""
    logging.info(f"Carregando dados centrais de {filename}...")
    try:
        df = pd.read_csv(filename, usecols=PLAYERANK_COLS)
        df.dropna(inplace=True)
        return df
    except FileNotFoundError:
        logging.error(f"ERRO: Arquivo {filename} não encontrado.")
        return pd.DataFrame()
    except Exception as e:
        logging.error(f"Erro ao carregar {filename}: {e}")
        return pd.DataFrame()

def load_player_data(filename="players.csv"):
    """Carrega os dados demográficos dos jogadores (data de nascimento)."""
    logging.info(f"Carregando dados dos jogadores de {filename}...")
    try:
        df = pd.read_csv(filename, usecols=PLAYERS_COLS)
        df.rename(columns={'wyId': 'playerId'}, inplace=True)
        df['birthDate'] = pd.to_datetime(df['birthDate'], errors='coerce')
        df.dropna(subset=['playerId', 'birthDate'], inplace=True)
        return df
    except FileNotFoundError:
        logging.error(f"ERRO: Arquivo {filename} não encontrado.")
        return pd.DataFrame()
    except Exception as e:
        logging.error(f"Erro ao carregar {filename}: {e}")
        return pd.DataFrame()

def load_match_dates(pattern="matches_*.csv"):
    """Carrega e concatena todos os arquivos de partidas para obter as datas."""
    logging.info(f"Carregando datas das partidas de {pattern}...")
    files = glob.glob(pattern)
    if not files:
        logging.error(f"ERRO: Nenhum arquivo encontrado com o padrão {pattern}.")
        return pd.DataFrame()
        
    df_list = []
    for f in files:
        try:
            df = pd.read_csv(f, usecols=MATCHES_COLS)
            df_list.append(df)
        except Exception as e:
            logging.warning(f"Não foi possível carregar {f}: {e}")
            
    df_matches = pd.concat(df_list, ignore_index=True)
    df_matches.rename(columns={'wyId': 'matchId'}, inplace=True)
    df_matches['date'] = pd.to_datetime(df_matches['date'], errors='coerce')
    df_matches.drop_duplicates(subset=['matchId'], inplace=True)
    df_matches.dropna(subset=['matchId', 'date'], inplace=True)
    return df_matches

def load_yellow_cards(pattern="events_*.csv"):
    """Carrega e concatena todos os eventos para encontrar cartões amarelos."""
    logging.info(f"Processando eventos de {pattern} para encontrar cartões amarelos...")
    files = glob.glob(pattern)
    if not files:
        logging.error(f"ERRO: Nenhum arquivo encontrado com o padrão {pattern}.")
        return pd.DataFrame()

    df_list = []
    for f in files:
        try:
            df = pd.read_csv(f, usecols=EVENTS_COLS)
            df_list.append(df)
        except Exception as e:
            logging.warning(f"Não foi possível carregar {f}: {e}")
            
    df_events = pd.concat(df_list, ignore_index=True)
    df_events.dropna(subset=['tags'], inplace=True)
    
    
    df_yellows = df_events[df_events['tags'].str.contains(YELLOW_CARD_TAG_ID)]
    
    
    df_yellows = df_yellows[['matchId', 'playerId']].drop_duplicates()
    
   
    df_yellows['TemCartaoAmarelo'] = 1
    return df_yellows



def create_final_dataset():
    """
    Executa todo o pipeline de ETL:
    1. Carrega os 4 conjuntos de dados necessários.
    2. Funde (merge) todos eles.
    3. Realiza a engenharia de features (IdadeDoJogador).
    4. Limpa o dataset final.
    """
    
 
    df_core = load_core_data()
    df_players = load_player_data()
    df_match_dates = load_match_dates()
    df_yellow_cards = load_yellow_cards()
    
    if any(df.empty for df in [df_core, df_players, df_match_dates, df_yellow_cards]):
        logging.critical("Um ou mais dataframes essenciais não puderam ser carregados. Abortando.")
        return None
    
    logging.info("Todos os dados brutos foram carregados. Iniciando fusão...")

 
    final_df = pd.merge(df_core, df_match_dates, on='matchId', how='left')
    final_df = pd.merge(final_df, df_players, on='playerId', how='left')
    final_df = pd.merge(final_df, df_yellow_cards, on=['matchId', 'playerId'], how='left')
    
    logging.info("Fusão concluída. Iniciando engenharia de features...")

  
    logging.info("Padronizando colunas de data para cálculo da idade...")
    final_df['date'] = pd.to_datetime(final_df['date'], errors='coerce', utc=True).dt.tz_localize(None)
    final_df['birthDate'] = pd.to_datetime(final_df['birthDate'], errors='coerce')
    final_df.dropna(subset=['date', 'birthDate'], inplace=True)
   
    logging.info("Calculando a idade do jogador...")
    final_df['IdadeDoJogador'] = (final_df['date'] - final_df['birthDate']).dt.days / 365.25
    
    final_df['TemCartaoAmarelo'] = final_df['TemCartaoAmarelo'].fillna(0).astype(int)
    
    logging.info("Engenharia de features concluída. Limpando o dataset final...")

 
    final_columns = [
        'matchId', 
        'playerId', 
        'roleCluster',       # Para as regras
        'playerankScore',    # Entrada Fuzzy 1: Desempenho
        'minutesPlayed',     # Entrada Fuzzy 2: Fadiga
        'IdadeDoJogador',    # Entrada Fuzzy 3: Idade
        'TemCartaoAmarelo'   # Entrada Fuzzy 4: Risco
    ]
    
    final_df = final_df[final_columns]
    

    final_df.dropna(inplace=True)
    
    logging.info("Processo concluído com sucesso!")
    
    return final_df


if __name__ == "__main__":
    
    
    final_dataset = create_final_dataset()
    
    if final_dataset is not None:
        logging.info("\n--- Informações do Dataset Final ---")
        final_dataset.info()
        
        logging.info("\n--- Amostra do Dataset Final ---")
        print(final_dataset.head())
        
        
        output_filename = "dataset_final_para_fuzzy.csv"
        final_dataset.to_csv(output_filename, index=False)
        logging.info(f"\nDataset final salvo como '{output_filename}'")