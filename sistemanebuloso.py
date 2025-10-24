import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import pandas as pd
import matplotlib.pyplot as plt
import logging 

#funcão de teste para aplicar o sistema nebuloso no dataset 
#============================================================================================================================
def aplicar_sistema_no_dataset(df_entrada, simulador, nome_arquivo_saida="dataset_benchmark.csv"):
  
    logging.info(f"Iniciando a aplicação do sistema nebuloso em {len(df_entrada)} linhas...")
    resultados_prioridade = []
    total_linhas = len(df_entrada)

    # Iterar sobre cada linha do DataFrame
    for index, row in df_entrada.iterrows():
        # Log de progresso a cada 1000 linhas
        if (index + 1) % 1000 == 0:
            logging.info(f"Processando linha {index + 1}/{total_linhas}...")

        try:
            # Calcular a prioridade usando a função contextual
            prioridade_calculada = calcular_prioridade_contextual(
                simulador,
                row['playerankScore'],
                row['minutesPlayed'],
                row['IdadeDoJogador'],
                row['TemCartaoAmarelo'],
                row['roleCluster']
            )
            resultados_prioridade.append(prioridade_calculada)
        except Exception as e:
            logging.warning(f"Erro ao processar linha {index} (playerId: {row.get('playerId', 'N/A')}, matchId: {row.get('matchId', 'N/A')}): {e}")
            resultados_prioridade.append(np.nan) # Adiciona NaN em caso de erro

    logging.info("Cálculo das prioridades concluído.")

    
    df_saida = df_entrada.copy()
    df_saida['PrioridadeSubstituicao'] = resultados_prioridade

    logging.info(f"Coluna 'PrioridadeCalculada' adicionada.")

    try:
        df_saida.to_csv(nome_arquivo_saida, index=False, float_format='%.4f')
        logging.info(f"Dataset de benchmark salvo com sucesso como '{nome_arquivo_saida}'.")
    except Exception as e:
        logging.error(f"Erro ao salvar o arquivo '{nome_arquivo_saida}': {e}")

    return df_saida

#============================================================================================================================

# --- Configuração ---
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

# --- PASSO 1: Carregar os Dados ---
try:
    df = pd.read_csv("dataset_final_para_fuzzy.csv")
    logging.info("Dataset 'dataset_final_para_fuzzy.csv' carregado com sucesso.")
except FileNotFoundError:
    logging.error("Dataset 'dataset_final_para_fuzzy.csv' não encontrado.")
    exit()

# --- PASSO 2: Definir os Universos de Discurso (COM MARGEM 5%) ---
uni_desempenho = np.arange(-0.134, 0.1881, 0.001) # Universo [-0.134, 0.188]
uni_fadiga     = np.arange(0, 127, 1)            # Universo [0, 126]
uni_idade      = np.arange(14.6, 42.8, 0.1)      # Universo [14.6, 42.7]
uni_risco      = np.arange(0, 1.1, 0.1)          # Universo binário [0, 1]
uni_prioridade = np.arange(0, 11, 1)             # Universo de saída [0, 10]
logging.info("Universos de discurso definidos com margem de 5%.")

# --- PASSO 3: Criar as Variáveis Nebulosas ---
desempenho = ctrl.Antecedent(uni_desempenho, 'desempenho')
fadiga     = ctrl.Antecedent(uni_fadiga, 'fadiga')
idade      = ctrl.Antecedent(uni_idade, 'idade')
risco      = ctrl.Antecedent(uni_risco, 'risco')
prioridade = ctrl.Consequent(uni_prioridade, 'prioridade')

# --- PASSO 4: Criar as Funções de Pertinência (Ajustadas aos Novos Universos) ---
# Os pontos centrais (mediana, média) são os mesmos da EDA, mas os limites se ajustam

# 4.1 Desempenho (playerankScore: Mediana ~0.004)
# Universo [-0.134, 0.188]
desempenho['Baixo'] = fuzz.trapmf(desempenho.universe, [-0.134, -0.134, -0.03, 0.004])
desempenho['Médio'] = fuzz.trimf(desempenho.universe, [-0.03, 0.004, 0.04]) 
desempenho['Alto']  = fuzz.trapmf(desempenho.universe, [0.004, 0.04, 0.188, 0.188])

# 4.2 Fadiga (minutesPlayed: Mediana 90)
# Universo [0, 126]
fadiga['Baixa'] = fuzz.trapmf(fadiga.universe, [0, 0, 40, 70])      
fadiga['Média'] = fuzz.trimf(fadiga.universe, [40, 70, 95])      
fadiga['Alta']  = fuzz.trapmf(fadiga.universe, [70, 95, 126, 126]) 

# 4.3 Idade (IdadeDoJogador: Média ~26.7)
# Universo [14.6, 42.7]
idade['Jovem']    = fuzz.trapmf(idade.universe, [14.6, 14.6, 22, 27]) 
idade['Pico']     = fuzz.trimf(idade.universe, [22, 27, 32])       
idade['Veterano'] = fuzz.trapmf(idade.universe, [27, 32, 42.7, 42.7]) 

# 4.4 Risco (TemCartaoAmarelo)
# Universo [0, 1] - Usando gaussianas estreitas para melhor interpolação
risco['SemRisco'] = fuzz.gaussmf(risco.universe, 0, 0.1)
risco['ComRisco'] = fuzz.gaussmf(risco.universe, 1, 0.1)

# 4.5 Prioridade de Substituição (Saída)
# Universo [0, 10] - Mantido
prioridade['Baixa'] = fuzz.trimf(prioridade.universe, [0, 0, 5])
prioridade['Média'] = fuzz.trimf(prioridade.universe, [0, 5, 10])
prioridade['Alta']  = fuzz.trimf(prioridade.universe, [5, 10, 10])

logging.info("Funções de pertinência definidas e ajustadas.")

# --- PASSO 5: Definir as Regras Nebulosas (EXPANDIDAS E CONTEXTUAIS) ---

# Regras de Prioridade Alta (Combinações Negativas Claras)
regra_A1 = ctrl.Rule(desempenho['Baixo'] & fadiga['Alta'], prioridade['Alta'])
regra_A2 = ctrl.Rule(desempenho['Baixo'] & idade['Veterano'] & fadiga['Média'], prioridade['Alta']) # Veterano jogando mal cansa rápido
regra_A3 = ctrl.Rule(fadiga['Alta'] & idade['Veterano'], prioridade['Alta'])
regra_A4 = ctrl.Rule(risco['ComRisco'] & fadiga['Alta'], prioridade['Alta']) # Risco + Cansaço = Muito Ruim
regra_A5 = ctrl.Rule(risco['ComRisco'] & desempenho['Baixo'], prioridade['Alta']) # Risco + Jogando Mal = Fora

# Regras de Prioridade Baixa (Cenários Positivos Claros - Estilo Guardiola)
regra_B1 = ctrl.Rule(desempenho['Alto'] & fadiga['Baixa'] & risco['SemRisco'], prioridade['Baixa'])
regra_B2 = ctrl.Rule(desempenho['Alto'] & idade['Jovem'] & risco['SemRisco'], prioridade['Baixa'])
regra_B3 = ctrl.Rule(desempenho['Médio'] & fadiga['Média'] & idade['Pico'] & risco['SemRisco'], prioridade['Baixa']) # Cenário "ideal" de controle
regra_B4 = ctrl.Rule(desempenho['Alto'] & fadiga['Média'] & risco['SemRisco'], prioridade['Baixa']) # Guardiola: Bom desempenho segura mesmo com fadiga média

# Regras de Prioridade Média (Cenários Intermediários ou de Trade-off)
regra_M1 = ctrl.Rule(desempenho['Baixo'] & fadiga['Média'], prioridade['Média'])
regra_M2 = ctrl.Rule(desempenho['Médio'] & fadiga['Alta'] & risco['SemRisco'], prioridade['Média']) # Cansado, mas jogando ok e sem risco
regra_M3 = ctrl.Rule(idade['Veterano'] & fadiga['Média'] & risco['SemRisco'], prioridade['Média']) # Veterano cansando, mas sem outros problemas
regra_M4 = ctrl.Rule(desempenho['Alto'] & fadiga['Alta'] & risco['SemRisco'], prioridade['Média']) # Excelente, mas muito cansado

# --- REGRAS CONTEXTUAIS DE RISCO (Baseadas na Posição) ---
# REGRA_RISCO_DEFENSOR = ctrl.Rule(risco['ComRisco'], prioridade['Alta']) # Se defensor, risco alto é prioridade alta
# REGRA_RISCO_MEIOCAMPO = ctrl.Rule(risco['ComRisco'] & (fadiga['Média'] | fadiga['Alta']), prioridade['Alta']) # Meio campo com risco e cansado -> Alta
# REGRA_RISCO_MEIOCAMPO2 = ctrl.Rule(risco['ComRisco'] & fadiga['Baixa'], prioridade['Média']) # Meio campo com risco mas descansado -> Média
# REGRA_RISCO_ATACANTE = ctrl.Rule(risco['ComRisco'], prioridade['Média']) # Se atacante, risco alto é prioridade média

# Vamos criar regras skfuzzy genéricas para risco e depois ponderar
regra_R1 = ctrl.Rule(risco['ComRisco'] & (fadiga['Média'] | fadiga['Alta']), prioridade['Alta']) # Risco + Cansaço -> Alta (Peso maior p/ Def/Meio)
regra_R2 = ctrl.Rule(risco['ComRisco'] & fadiga['Baixa'], prioridade['Média']) # Risco sem cansaço -> Média (Peso maior p/ Atacante)
regra_R3 = ctrl.Rule(risco['ComRisco'] & idade['Veterano'], prioridade['Média']) # Risco + Veterano -> Média (Reforça a Média/Alta)
regra_R4 = ctrl.Rule(risco['ComRisco'] & desempenho['Médio'], prioridade['Média']) # Risco + desempenho Ok -> Média

# Conjunto Base de Regras (sem as contextuais explícitas ainda)
conjunto_regras_base = [
    regra_A1, regra_A2, regra_A3, regra_A4, regra_A5,
    regra_B1, regra_B2, regra_B3, regra_B4,
    regra_M1, regra_M2, regra_M3, regra_M4,
    regra_R1, regra_R2, regra_R3, regra_R4
]
logging.info(f"{len(conjunto_regras_base)} Regras base definidas.")


# --- PASSO 6: Montar o Sistema de Controle ---
sistema_ctrl_base = ctrl.ControlSystem(conjunto_regras_base)
logging.info("Sistema de Controle Base montado.")

# --- PASSO 7: Criar a Simulação ---
simulacao = ctrl.ControlSystemSimulation(sistema_ctrl_base)
logging.info("Simulação pronta.")

# --- FUNÇÃO PARA APLICAR REGRAS CONTEXTUAIS ---
#usando a lógica de Pep Guardiola para ajustar a prioridade de substituição 
def calcular_prioridade_contextual(simulador, inp_desempenho, inp_fadiga, inp_idade, inp_risco, inp_posicao):
    """Calcula a prioridade aplicando regras base e ajustando pelo contexto da posição."""

    # 1. Aplicar regras base
    simulador.input['desempenho'] = inp_desempenho
    simulador.input['fadiga'] = inp_fadiga
    simulador.input['idade'] = inp_idade
    simulador.input['risco'] = inp_risco
    simulador.compute()
    prioridade_base = simulador.output['prioridade']

    # 2. Lógica Contextual (Ajuste baseado na posição e risco)
    prioridade_final = prioridade_base
    is_defensor = 'CB' in inp_posicao # Verifica se 'CB' está no nome da posição
    is_meio_campo = 'MF' in inp_posicao # Verifica se 'MF' está no nome da posição
    is_atacante = 'FW' in inp_posicao # Verifica se 'FW' está no nome da posição

    if inp_risco >= 0.9: # Se 'ComRisco' está fortemente ativado
        if is_defensor:
            # Se defensor com risco, forçar prioridade alta (ou aumentar significativamente)
            prioridade_final = max(prioridade_base, 8.0) # Garante pelo menos 8
            logging.debug(f"Contexto: Defensor com risco -> Prioridade ajustada para {prioridade_final:.2f}")
        elif is_meio_campo and inp_fadiga >= 65: # Se meio-campo com risco E cansado
             prioridade_final = max(prioridade_base, 7.5) # Garante pelo menos 7.5
             logging.debug(f"Contexto: Meio-campo com risco e cansado -> Prioridade ajustada para {prioridade_final:.2f}")
        elif is_atacante:
             # Se atacante com risco, a prioridade base (provavelmente Média pelas regras R*) já é razoável
             # Poderíamos até reduzir um pouco se o desempenho for alto
             if inp_desempenho >= 0.05: # Desempenho Alto
                 prioridade_final = min(prioridade_base, 6.0) # Limita a prioridade a 6
                 logging.debug(f"Contexto: Atacante com risco mas jogando bem -> Prioridade limitada para {prioridade_final:.2f}")
             else:
                  logging.debug(f"Contexto: Atacante com risco -> Prioridade base {prioridade_base:.2f} mantida.")
        # Adicione mais lógica contextual se necessário

    return prioridade_final

# --- PASSO 8: Teste do Sistema com Exemplos  ---

logging.info("\n--- TESTANDO O SISTEMA COM EXEMPLOS CONTEXTUAIS ---")

# Exemplo 1: Jogador Jovem (21), jogando bem (0.05), pouco cansado (30min), sem risco (0), Meio-Campo ('central MF')
# Esperado: Prioridade Baixa
p1 = calcular_prioridade_contextual(simulacao, 0.05, 30, 21, 0, 'central MF')
print(f"Exemplo 1 (Jovem MF, Bem, Descansado, Sem Risco): Prioridade = {p1:.2f}")

# Exemplo 2: Jogador Veterano (34), cansado (85min), desempenho médio (0.001), COM RISCO (1), Zagueiro ('right CB')
# Esperado: Prioridade Alta (devido a Risco + Defensor)
p2 = calcular_prioridade_contextual(simulacao, 0.001, 85, 34, 1, 'right CB')
print(f"Exemplo 2 (Veterano CB, Cansado, Médio, Com Risco): Prioridade = {p2:.2f}")

# Exemplo 3: Jogador Pico (29), muito cansado (95min), desempenho médio (0.0), COM RISCO (1), Meio-Campo ('left MF')
# Esperado: Prioridade Alta (Risco + Meio-Campo Cansado)
p3 = calcular_prioridade_contextual(simulacao, 0.0, 95, 29, 1, 'left MF')
print(f"Exemplo 3 (Pico MF, Muito Cansado, Médio, Com Risco): Prioridade = {p3:.2f}")

# Exemplo 4: Jogador Pico (25), cansado (80min), desempenho Alto (0.08), COM RISCO (1), Atacante ('central FW')
# Esperado: Prioridade Média (Atacante com risco, desempenho alto segura um pouco)
p4 = calcular_prioridade_contextual(simulacao, 0.08, 80, 25, 1, 'central FW')
print(f"Exemplo 4 (Pico FW, Cansado, Alto Desempenho, Com Risco): Prioridade = {p4:.2f}")

# --- Aplicação no Dataset  ---
print("\n--- Aplicando o sistema contextual nas 5 primeiras linhas do dataset ---")
resultados_contextuais = []
for index, row in df.head(5).iterrows():
    try:
        prioridade_calc = calcular_prioridade_contextual(
            simulacao,
            row['playerankScore'],
            row['minutesPlayed'],
            row['IdadeDoJogador'],
            row['TemCartaoAmarelo'],
            row['roleCluster'] # Passando a posição
        )
        resultados_contextuais.append(prioridade_calc)
        print(f"Linha {index}: Posição={row['roleCluster']}, Score={row['playerankScore']:.3f}, Min={row['minutesPlayed']}, Idade={row['IdadeDoJogador']:.1f}, Risco={row['TemCartaoAmarelo']} -> Prioridade = {prioridade_calc:.2f}")
    except Exception as e:
        print(f"Erro ao processar linha {index}: {e}")
        resultados_contextuais.append(np.nan)

df_benchmark = aplicar_sistema_no_dataset(df, simulacao, nome_arquivo_saida="dataset_benchmark.csv")

# --- Visualização Opcional da Última Simulação (Exemplo 4) ---
prioridade.view(sim=simulacao)
plt.show()

logging.info("\n--- FIM DO SCRIPT ---")