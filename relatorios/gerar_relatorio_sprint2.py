# -*- coding: utf-8 -*-
"""Gera o Relatório Final do Sprint 2 em PDF a partir dos resultados executados."""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from estilo import capa, sumario, figura, tabela, caixa, kpis, gerar_pdf, GRUPO, TURMA, AUTORIA

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S1, S2 = os.path.join(BASE, "sprint1"), os.path.join(BASE, "sprint2")
FIG, RES = os.path.join(S2, "figures"), os.path.join(S2, "results")
SAIDA = os.path.join(BASE, "relatorios", "SPRINT2_FORZY_CQ_2TIAP_FORZY_QUANTUM.pdf")

D  = json.load(open(os.path.join(RES,"resumo_dataset_sprint2.json"), encoding="utf-8"))
IF = json.load(open(os.path.join(RES,"info_features.json"), encoding="utf-8"))
CA = json.load(open(os.path.join(RES,"calibracao_quantica.json"), encoding="utf-8"))
BM = json.load(open(os.path.join(RES,"resultados_benchmark_sprint2.json"), encoding="utf-8"))
EN = json.load(open(os.path.join(RES,"escalabilidade_ruido.json"), encoding="utf-8"))
R1 = json.load(open(os.path.join(S1,"results","resultados_sprint1.json"), encoding="utf-8"))
cfg = BM["config"]

n = lambda x, k=4: ("—" if x is None or (isinstance(x,float) and np.isnan(x)) else f"{x:.{k}f}".replace(".", ","))
pct = lambda x, k=1: f"{100*x:.{k}f}".replace(".", ",") + "%"
def bus(lst, nome, campo="modelo"):
    for r in lst:
        if r[campo] == nome: return r
    raise KeyError(nome)
def mil(x):
    """Separador de milhar brasileiro; aceita float inteiro."""
    return format(int(round(float(x))), ",").replace(",", ".")

fg = 0
def F(nome, legenda, larg="100%"):
    global fg; fg += 1
    return figura(os.path.join(FIG, nome), fg, legenda, larg)
tb = 0
def T(df, legenda, **kw):
    global tb; tb += 1
    return tabela(df, tb, legenda, **kw)

C1 = BM["cenario1"]; C2 = BM["cenario2"]
c1_cls = bus(C1, "Random Forest (clássico)"); c1_hib = bus(C1, "Híbrido: features clássicas + QSVC")
c1_qtc = bus(C1, "Quântico puro: leitura instantânea + QSVC")
c1_svm = bus(C1, "SVM-RBF (clássico)"); c1_mlp = bus(C1, "Rede Neural MLP (clássico)")
c2_cls = bus(C2, "Random Forest (clássico)"); c2_hib = bus(C2, "Híbrido: features clássicas + QSVC")
c2_qtc = bus(C2, "Quântico puro: leitura instantânea + QSVC")
rob = BM["robustez_cenario1"]
rob_cls = bus(rob, "Random Forest (clássico)"); rob_hib = bus(rob, "Híbrido: features clássicas + QSVC")
rob_qtc = bus(rob, "Quântico puro: leitura instantânea + QSVC")
_bj = pd.DataFrame(IF["busca_janela"])
SPREAD_JANELA = float(_bj["AUC"].max() - _bj["AUC"].min())
_nisq_df = pd.DataFrame(EN["nisq"])
NISQ_MIN, NISQ_MAX = float(_nisq_df["AUC"].min()), float(_nisq_df["AUC"].max())
_c1_pareados = [r for r in BM["cenario1"] if r["familia"] == "classico"]
MELHOR_CLS1 = max(_c1_pareados, key=lambda r: r["f1_macro"])
_c2_pareados = [r for r in BM["cenario2"] if r["familia"] == "classico"]
MELHOR_CLS2 = max(_c2_pareados, key=lambda r: r["f1_macro"])
_esc = pd.DataFrame(EN["escalabilidade"])
_h_auc = _esc["Hibrido_QSVC_AUC"].tolist()

fm_tab = pd.DataFrame(CA["feature_maps"])
fx_tab = pd.DataFrame(CA["faixas"])
esc = pd.DataFrame(EN["escalabilidade"]); p5 = EN["ponto_5000"]
nisq = pd.DataFrame(EN["nisq"]); degr = pd.DataFrame(EN["degradacao_ruido"])
gkf = pd.DataFrame(EN["groupkfold_classico"])

H = []
H.append(capa(
    "Validação e aprimoramento do QML: arquitetura híbrida clássico + quântico sob ruído e dados adversariais",
    "Evolução direta da POC do Sprint 1: dataset de 6.000 leituras com nove sensores, ruído controlado, "
    "amostras adversariais e deriva de calibração; pipeline híbrido de extração clássica de "
    "características com classificação quântica.",
    f"O Sprint 2 reutiliza o dataset, os baselines e o código Qiskit do Sprint 1 e os leva a um regime "
    f"realista. A arquitetura híbrida (72 descritores estatísticos e espectrais → PCA(4) → SMOTE → "
    f"ZZFeatureMap → QSVC) eleva o F1-score macro do ramo quântico de "
    f"<b>{n(c1_qtc['f1_macro'],4)}</b> para <b>{n(c1_hib['f1_macro'],4)}</b> na detecção de anomalias — "
    f"ganho de {n(abs(c1_hib['f1_macro']-c1_qtc['f1_macro'])*100,1)} pontos percentuais sobre o quântico "
    f"puro —, ficando a "
    f"{n(abs(max(r['f1_macro'] for r in BM['cenario1'] if r['familia']=='classico')-c1_hib['f1_macro'])*100,1)} "
    f"pontos do melhor modelo clássico, com custo de inferência "
    f"{n(c1_hib['tempo_inferencia_ms_amostra']/max(c1_cls['tempo_inferencia_ms_amostra'],1e-9),0)}× maior.",
    {"Disciplina": "Computação Quântica e IA", "Sprint": "Sprint 2 — Validação e aprimoramento",
     "Cliente": "FORZY — plataforma Digital Twin", "Turma": TURMA, "Grupo": GRUPO, "Aluno": AUTORIA,
     "Protocolo": "hold-out por ciclo de produção (treino: ciclos 1–6 · teste: ciclos 7–8)",
     "Reprodutibilidade": "semente aleatória 42 em todas as etapas"},
    "Sprint 2"))

H.append(sumario([
    "Introdução — a progressão do Sprint 1 para o Sprint 2",
    "Refinamento do dataset",
    "Arquitetura híbrida (clássico + QML)",
    "Benchmarking e métricas",
    "Visualização e análise dos resultados",
    "Conclusões e ponte para o Sprint 3",
    "Referências",
    "Apêndice — Reprodutibilidade"]))

# ===================================================== 1. INTRODUÇÃO
r1c1 = R1["cenario1"]; r1c2 = R1["cenario2"]
H.append('<h1 class="sec">1. Introdução — a progressão do Sprint 1 para o Sprint 2</h1>')
H.append(f"""
<p>Este relatório é a continuação direta da prova de conceito entregue no Sprint 1. Nada foi
reconstruído do zero: o gerador de dataset, os modelos de referência e o código Qiskit foram
<b>reaproveitados e estendidos</b>. O que muda é o regime de exigência — o Sprint 1 respondeu “o QML
funciona?”, e o Sprint 2 responde “o QML sobrevive a dados realistas, e a que custo?”.</p>

<h2>1.1 O que o Sprint 1 estabeleceu</h2>
<p>A POC mostrou que o QSVC é competitivo na detecção de anomalias — AUC-ROC de
{n(r1c1['quantico']['auc_roc'])} contra {n(r1c1['classico']['auc_roc'])} do SVM-RBF — e que o VQC fica
substancialmente abaixo do Random Forest na predição de manutenção
({n(r1c2['quantico']['f1_macro'])} contra {n(r1c2['classico']['f1_macro'])} de F1-score macro), a um
custo de treinamento {n(r1c2['quantico']['tempo_treino_s']/r1c2['classico']['tempo_treino_s'],0)}× maior.
O Sprint 1 também identificou o efeito de <b>concentração de kernel</b>: a faixa de codificação angular
move a AUC-ROC entre 0,4268 e 0,9974, sendo o hiperparâmetro mais influente de todo o pipeline.</p>

<h2>1.2 O que o Sprint 2 acrescenta</h2>
<p>Cinco evoluções, todas motivadas por limitações explicitamente reconhecidas no relatório anterior:</p>
<ul>
<li><b>Dataset realista.</b> De 1.500 para {mil(D['n_registros'])} leituras, de 5 para 9 sensores, com
ruído gaussiano de SNR controlado, amostras adversariais, deriva de calibração e uma nova família de
anomalia multivariada (seção&nbsp;2).</li>
<li><b>Protocolo de avaliação corrigido.</b> O Sprint 1 usou partição aleatória sobre uma série
temporal, o que gera vazamento por autocorrelação. O Sprint 2 adota <b>hold-out por ciclo de
produção</b> (seção&nbsp;2.5), com o teste correspondendo a períodos inteiros nunca vistos.</li>
<li><b>Arquitetura híbrida.</b> Em vez de opor clássico e quântico, o pipeline combina os dois: a etapa
clássica extrai 72 descritores estatísticos e espectrais e a etapa quântica classifica (seção&nbsp;3).</li>
<li><b>Substituição do VQC pelo QSVC multiclasse no ramo quântico principal.</b> Decisão direta do
achado de custo do Sprint 1 — o VQC exigiria cerca de 1,4 hora por treinamento nesta escala. O VQC
permanece treinado e exportado como referência e é reutilizado no Sprint 3.</li>
<li><b>Estudo de ruído NISQ.</b> Quantificação do efeito de shots finitos e de despolarização sobre o
kernel quântico (seção&nbsp;4.5), preparando a discussão de hardware real.</li>
</ul>""")
H.append(caixa("nota", "Continuidade explícita",
  "O arquivo <code>sprint1/src/01_gerar_dataset.py</code> evoluiu para "
  "<code>sprint2/src/01_gerar_dataset_v2.py</code> mantendo o mesmo modelo físico (mesmas equações de "
  "corrente, rotação, inércia térmica e vibração) e a mesma regra de rotulagem por índice de condição; "
  "acrescentam-se quatro sensores, os mecanismos de ruído e o regime multivariado. Os baselines "
  "clássicos (SVM-RBF, Random Forest) e a configuração de codificação angular calibrada no Sprint 1 "
  "([0,&nbsp;π/2]) são reaproveitados sem alteração."))

# ===================================================== 2. DATASET
H.append('<h1 class="sec">2. Refinamento do dataset</h1>')
ROT9 = {"tensao_V":"Tensão (V)","corrente_A":"Corrente (A)","temperatura_C":"Temperatura (°C)",
        "rotacao_RPM":"Rotação (RPM)","vibracao_mm_s":"Vibração (mm/s)","pressao_bar":"Pressão (bar)",
        "eficiencia_pct":"Eficiência (%)","thd_tensao_pct":"THD de tensão (%)",
        "corrente_partida_A":"Corrente de partida (A)"}
est = pd.DataFrame(D["estatisticas"]).T.reset_index()
est.columns = ["Variável","Média","Desvio","Mínimo","Mediana","Máximo"]
est["Variável"] = est["Variável"].map(ROT9)
dic = pd.read_csv(os.path.join(S2,"data","dicionario_dados_sprint2.csv"))
dic.columns = ["Variável","Tipo","Unidade","Faixa esperada","Descrição"]
dic["Tipo"] = dic["Tipo"].replace({"datetime":"data/hora","categorico":"categórico"})

H.append(f"""
<h2>2.1 Escala, ciclos de produção e novas variáveis</h2>
<p>O dataset passou a cobrir <b>{mil(D['n_registros'])} leituras</b> (uma por minuto, cerca de 4,2 dias de
operação) organizadas em <b>{D['n_ciclos']} ciclos de produção</b>. Cada ciclo tem a estrutura real de
uma planta: transitório de partida (3&nbsp;min), operação sob um roteiro de regimes e parada programada
de 25 a 45&nbsp;minutos. Essa organização é o que torna possível o protocolo de avaliação por ciclo
descrito na seção&nbsp;2.5.</p>
<p>Quatro sensores foram acrescentados aos cinco do Sprint 1, cada um trazendo informação diagnóstica
que os originais não carregam:</p>
<ul>
<li><b>Pressão do circuito de lubrificação/refrigeração (bar).</b> Cai com o desgaste e com falha de
refrigeração — permite distinguir superaquecimento por perda de refrigeração de superaquecimento por
sobrecarga elétrica.</li>
<li><b>Eficiência energética (%).</b> Razão entre potência mecânica e elétrica. Degrada com desgaste,
sobrecarga, desbalanceamento e temperatura elevada; é o indicador mais direto do custo operacional da
degradação.</li>
<li><b>THD de tensão (%).</b> Distorção harmônica total. Cresce com desbalanceamento de carga e
sobrecarga; é a assinatura elétrica de problemas que a corrente RMS sozinha não revela.</li>
<li><b>Corrente de partida (A).</b> Pico de <i>inrush</i> do ciclo. Cresce com o desgaste acumulado da
máquina e funciona como um indicador de tendência entre ciclos, não dentro do ciclo.</li>
</ul>
<p>Foi acrescentado ainda um regime inédito: a <b>anomalia multivariada</b>, em que falha de refrigeração
e desbalanceamento de carga coexistem ({D['regimes'].get('multivariada',0)} registros). É o caso em que
nenhum canal isolado sai claramente da faixa, mas a combinação é inequivocamente anômala — exatamente o
tipo de padrão em que o kernel quântico, por incorporar correlações de segunda ordem, deveria ter
vantagem estrutural.</p>""")
H.append(T(dic, "Dicionário de dados do Sprint 2. As colunas <code>regime</code>, "
              "<code>indice_condicao</code>, <code>snr_db</code>, <code>adversarial</code> e as de "
              "deriva são metadados de rastreabilidade e <b>não</b> são fornecidas a nenhum modelo.",
           alinhar_num=False))
H.append(T(est, "Estatísticas descritivas dos nove canais sobre as 6.000 leituras.", casas=2))
H.append(F("s2_series_temporais.png",
  "Série temporal completa dos nove sensores. O sombreamento identifica o regime; as faixas cinzas são "
  "as paradas programadas e as azuis, os transitórios de partida. Note o degrau da corrente de partida "
  "entre ciclos (crescimento do inrush com o desgaste acumulado) e as duas recalibrações do "
  "acelerômetro."))

H.append(f"""
<h2>2.2 Ruído gaussiano com SNR controlado</h2>
<p>Ruído gaussiano foi injetado nos três canais mais sujeitos a interferência eletromagnética e a
limitações de transdutor — temperatura, corrente e vibração — com <b>relação sinal-ruído variando de
{n(D['snr_db'][0],1)} a {n(D['snr_db'][1],1)}&nbsp;dB</b>, sorteada por blocos de 200 minutos para emular
condições distintas de instalação ao longo da operação.</p>
<p>Uma decisão metodológica merece registro: o SNR foi definido sobre a <b>componente variável</b> do
sinal (sua variância), e não sobre a potência total. A razão é que o nível médio de um sensor
industrial — 220&nbsp;V de tensão, 60&nbsp;°C de temperatura — não carrega informação de diagnóstico;
usar a potência total inflaria artificialmente o sinal e, a 10&nbsp;dB, produziria ruído de dezenas de
graus Celsius, fisicamente absurdo. Com a definição adotada, 10&nbsp;dB correspondem a um desvio de
ruído da ordem de 3&nbsp;°C na temperatura e 0,95&nbsp;A na corrente — valores compatíveis com
instrumentação industrial de baixo custo.</p>

<h2>2.3 Amostras adversariais: anomalias mascaradas por ruído</h2>
<p>Em <b>{D['n_adversarial']} amostras</b> — {n(D['pct_adversarial_das_anomalias'],0)}% de todas as
anomalias — a assinatura de falha foi deliberadamente atenuada em direção à média da operação normal,
com fator de mascaramento sorteado entre 0,72 e 0,94, e recebeu ruído adicional. O <b>rótulo, porém,
continua derivado da condição física verdadeira</b>, calculada antes do mascaramento. São, portanto,
amostras genuinamente adversariais: o modelo vê algo que parece normal e precisa acertar “anomalia”.
Essa é a única parte do dataset em que os modelos realmente se diferenciam — e é onde concentramos a
análise de robustez da seção&nbsp;5.2.</p>""")
H.append(F("s2_ruido_adversarial.png",
  "Acima, o SNR aplicado por bloco de 200 minutos. Abaixo, o sinal de vibração com as amostras "
  "adversariais destacadas em vermelho — visivelmente deslocadas para a faixa de operação normal."))
H.append(F("s2_adversarial_distribuicoes.png",
  "Distribuição de três sensores em três grupos. A curva amarela (anomalias adversariais) sobrepõe-se "
  "quase completamente à verde (operação normal), enquanto a vermelha (anomalias visíveis) está "
  "claramente separada. É essa sobreposição que os modelos precisam vencer."))
H.append(f"""
<h2>2.4 Deriva temporal de calibração</h2>
<p>Dois mecanismos de deriva foram simulados, ambos comuns em campo. O primeiro é um <b>erro de ganho
no acelerômetro</b>, com coeficiente de 12% por período completo; como há recalibração nas paradas
programadas dos ciclos 4 e 7, a <b>deriva efetivamente observada nos dados é de
{n(100*(D['drift_ganho_vibracao_max']-1),1)}%</b>. O segundo é um <b>erro de offset no PT100</b>, que
acumula {n(D['drift_offset_temp_max'],1)}&nbsp;°C sem recalibração. A deriva não altera os rótulos — ela desloca
a relação entre o que o sensor mede e o que a máquina realmente faz, que é precisamente o que corrói o
desempenho de modelos treinados em dados antigos.</p>""")
H.append(F("s2_drift_sensores.png",
  "Deriva de calibração dos dois sensores. As duas quedas abruptas no fator de ganho correspondem às "
  "recalibrações nas paradas programadas dos ciclos 4 e 7.", "88%"))
H.append(f"""
<h2>2.5 Pré-processamento para a integração híbrida</h2>
<p>O pré-processamento tem quatro etapas, todas ajustadas exclusivamente no conjunto de treino.</p>
<h3>Janelamento temporal</h3>
<p>A série é convertida em janelas deslizantes. <b>Tamanho e passo foram otimizados conjuntamente</b>,
por busca em grade sobre {IF['n_configuracoes_avaliadas']} combinações (6 tamanhos × 3 passos, menos a
combinação de janela 5 min com passo 5 min, que não produz sobreposição), com
critério de AUC-ROC do Random Forest sob o protocolo de avaliação por ciclo. A configuração vencedora
tem <b>{IF['janela_min']} minutos de janela e passo de {IF['passo_min']} minuto</b>, isto é,
<b>{n(IF['sobreposicao_pct'],1)}% de sobreposição</b>, produzindo <b>{mil(IF['n_janelas'])} janelas</b>.
Janelas que atravessam a fronteira entre dois ciclos são descartadas, porque misturariam contextos
operacionais distintos.</p>
<p>O resultado da busca merece registro por ser negativo: <b>nenhuma configuração se distingue das
demais além do ruído amostral</b> — a diferença entre a melhor e a pior AUC-ROC das
{IF['n_configuracoes_avaliadas']} configurações é de apenas {n(SPREAD_JANELA,4)}. O passo de
1 minuto foi então escolhido pelo critério de desempate documentado no código: maior densidade temporal
significa maior resolução de monitoramento (o gêmeo digital reavalia o ativo a cada minuto, e não a
cada três) e maior volume disponível para o estudo de escalabilidade da seção&nbsp;4.3.</p>""")
bj = pd.DataFrame(IF["busca_janela"])
bj = bj[["janela","passo","sobreposicao_pct","n_janelas","AUC","F1"]]
bj.columns = ["Janela (min)","Passo (min)","Sobreposição (%)","Nº de janelas","AUC-ROC","F1-score"]
H.append(T(bj, f"Busca conjunta de tamanho de janela e passo sob hold-out por ciclo "
              f"({IF['n_configuracoes_avaliadas']} configurações). Todas as combinações ficam dentro "
              f"de {n(SPREAD_JANELA,4)} de AUC-ROC — faixa indistinguível do ruído amostral —, o que indica que o "
              "sinal de diagnóstico é predominantemente instantâneo. O critério de seleção restringe "
              "às configurações estatisticamente empatadas com a melhor (margem de 0,001 de AUC) e "
              "decide por F1-score e, no desempate, pela maior densidade temporal.", casas=4))
H.append(f"""
<h3>Protocolo de avaliação — hold-out por ciclo de produção</h3>
<p>Esta é a correção metodológica mais importante do sprint. Com passo de 1&nbsp;minuto, duas janelas
vizinhas compartilham 14 das 15 leituras: uma partição aleatória colocaria janelas quase idênticas em
treino e teste. Medimos o efeito com o mesmo Random Forest sobre as mesmas características: sob
partição aleatória estratificada, a AUC-ROC é de <b>{n(IF['auc_particao_aleatoria'])}</b>; sob hold-out
por ciclo, <b>{n(IF['auc_holdout_por_ciclo'])}</b>. A diferença em AUC é pequena porque a métrica está
saturada neste problema — e é exatamente esse o ponto: <b>com partição aleatória não há como distinguir
generalização de memorização</b>, porque o modelo é avaliado em janelas que compartilham 14 dos 15
minutos com janelas que ele viu no treino. Só o protocolo por ciclo permite atribuir a diferença entre
dois modelos à capacidade de generalizar, e é ele que sustenta todas as comparações deste relatório.
Sob esse protocolo (treino: ciclos 1 a 6, com
{mil(cfg['n_treino_completo'])} janelas; teste: ciclos 7 e 8, com {mil(cfg['n_teste'])} janelas), o teste
corresponde a períodos de operação inteiros nunca vistos, e as métricas voltam a ser informativas.</p>
<h3>Normalização, redução e balanceamento</h3>
<ul>
<li><b>Padronização</b> com <code>StandardScaler</code> sobre os 72 descritores.</li>
<li><b>PCA com {cfg['n_qubits']} componentes</b>, ajustado ao número de qubits disponível.</li>
<li><b>SMOTE</b> aplicado <i>somente ao conjunto de treino</i>, depois do PCA e antes da codificação
angular. Aplicá-lo antes da partição seria vazamento; aplicá-lo ao teste destruiria a representatividade
da métrica.</li>
<li><b>Codificação angular</b> com <code>MinMaxScaler</code> para <b>[0,&nbsp;π/2]</b>, faixa calibrada
na seção&nbsp;3.3.</li>
</ul>
<p><b>Registro de desvio de especificação.</b> O enunciado prescreve <code>MinMaxScaler</code> para
[−π,&nbsp;π]. Essa configuração foi executada e está reportada como linha de base na Tabela&nbsp;4
(seção&nbsp;3.3), mas <b>não</b> é a adotada no pipeline entregue: ela custa
{n((CA['faixas'][2]['AUC']-CA['faixas'][0]['AUC'])*100,2)} pontos percentuais de AUC-ROC e
{n((CA['faixas'][2]['F1']-CA['faixas'][0]['F1'])*100,2)} pontos de F1-score, por concentração de
kernel. A decisão de adotar [0,&nbsp;π/2] é deliberada, medida e documentada; o benchmark, a exportação
de modelos e o serviço do Sprint 3 usam a faixa calibrada.</p>""")
H.append(F("s2_correlacao.png",
  "Correlação de Pearson entre os nove sensores. A eficiência energética é fortemente anticorrelacionada "
  "com temperatura e corrente, e a corrente de partida é quase ortogonal aos demais canais — ela carrega "
  "informação entre ciclos, e não dentro do ciclo.", "68%"))

# ===================================================== 3. ARQUITETURA HÍBRIDA
H.append('<h1 class="sec">3. Arquitetura híbrida (clássico + QML)</h1>')
H.append(f"""
<h2>3.1 Desenho do pipeline</h2>
<p>A hipótese central do Sprint 2 é que a limitação do ramo quântico no Sprint 1 não estava no
classificador, e sim na <b>representação de entrada</b>: quatro componentes principais de cinco leituras
instantâneas carregam pouca informação sobre a dinâmica da falha. A arquitetura híbrida ataca
exatamente isso — mantém o classificador quântico e enriquece o que chega até ele.</p>
<pre class="claro">ExtratorFeaturesClássicas  →  StandardScaler  →  PCA(4)  →  SMOTE  →  MinMaxScaler[0, π/2]  →  QSVC
    (janela 15×9 → 72)          (etapa clássica, scikit-learn / imbalanced-learn)        (etapa quântica, Qiskit)</pre>
<p>O pipeline é um objeto <code>imblearn.pipeline.Pipeline</code>, o que garante que todas as
transformações sejam ajustadas apenas no treino a cada partição e que o objeto inteiro seja
serializável — requisito para o serviço de inferência do Sprint 3.</p>

<h2>3.2 Etapa clássica: extração de características</h2>
<p>Para cada um dos 9 sensores e para cada janela de 15 minutos, extraem-se <b>8 descritores</b>,
totalizando <b>{IF['n_features_classicas']} características</b>:</p>
<ul>
<li><b>Domínio do tempo:</b> média, desvio-padrão, RMS, <b>curtose</b> (sensível a impactos e a picos
transitórios, assinatura de defeito de rolamento), <b>inclinação</b> (coeficiente da regressão linear na
janela, que captura tendência — o sinal de degradação gradual) e amplitude (máximo menos mínimo).</li>
<li><b>Domínio da frequência (FFT):</b> <b>entropia espectral</b> normalizada, que distingue um sinal
periódico limpo de um ruidoso, e a <b>fração de energia em alta frequência</b>, indicador clássico de
degradação mecânica.</li>
</ul>
<p>A extração é totalmente vetorizada em NumPy e SciPy: as {mil(IF['n_janelas'])} janelas do dataset
completo são processadas em <b>{n(IF['tempo_extracao_s'],3)}&nbsp;s</b>, ou
{n(IF['tempo_extracao_ms_por_janela'],4)}&nbsp;ms por janela — desprezível frente ao custo da etapa
quântica, e a razão pela qual a extração pode viver dentro do próprio Pipeline sem penalizar a
latência de inferência do Sprint 3.</p>

<h2>3.3 Calibração da faixa de codificação angular</h2>
<p>A especificação do sprint sugere <code>MinMaxScaler</code> para [−π,&nbsp;π]. Medimos essa
configuração e a comparamos a faixas mais estreitas, replicando sobre o dataset refinado o estudo
iniciado no Sprint 1. O resultado confirma-se e agora vem acompanhado de um <b>diagnóstico direto da
concentração de kernel</b>: a média e o desvio dos elementos fora da diagonal da matriz de kernel.</p>""")
fx = fx_tab[["faixa","AUC","F1","kernel_media_fora_diagonal","kernel_desvio_fora_diagonal"]].copy()
fx.columns = ["Faixa de codificação","AUC-ROC","F1-score","Fidelidade média fora da diagonal","Desvio"]
fx["Faixa de codificação"] = fx["Faixa de codificação"].str.replace("pi","π",regex=False)
H.append(T(fx, "Impacto da faixa de codificação angular sobre o QSVC híbrido (ZZFeatureMap reps=2, "
              "1.000 janelas de treino). A última coluna é o diagnóstico da concentração: em "
              "[−π, π] a fidelidade média entre pares distintos cai para 0,1149, próxima do valor "
              "de colapso 2⁻⁴ = 0,0625, e a matriz de kernel aproxima-se da identidade.",
           casas=4, destaque=["[-π, π] (especificado)"],
           destaque_verde=[CA["faixa_adotada"]["nome"].replace("pi","π")]))
H.append(F("s2_calibracao_faixa.png",
  "À esquerda, desempenho por faixa de codificação. À direita, o diagnóstico de concentração: a "
  "fidelidade média fora da diagonal cresce de 0,11 em [−π, π] para 0,86 em [0, π/8]. O ponto ótimo "
  "não é o extremo — em [0, π/8] o kernel perde poder discriminativo por excesso de similaridade —, "
  "mas o meio-termo em [0, π/2]."))
H.append(caixa("achado", "Por que [0, π/2] e não [−π, π]",
  f"Seguir literalmente a faixa [−π, π] custaria <b>{n(abs(fx_tab.iloc[0]['AUC']-CA['faixas'][2]['AUC'])*100,2)} "
  f"pontos percentuais de AUC-ROC</b> ({n(fx_tab.iloc[0]['AUC'])} contra "
  f"{n(CA['faixas'][2]['AUC'])}) e <b>{n(abs(fx_tab.iloc[0]['F1']-CA['faixas'][2]['F1'])*100,2)} pontos "
  "de F1-score</b>. Como a especificação não é arbitrária — ela vem da convenção do ZZFeatureMap, cujos "
  "termos de segunda ordem usam (π − x<sub>i</sub>)(π − x<sub>j</sub>) —, documentamos a medição e "
  "adotamos a faixa calibrada, mantendo a configuração especificada como linha de base reportada."))
H.append("""
<h2>3.4 Comparação de quantum feature maps</h2>
<p>Quatro famílias de codificação foram avaliadas sobre exatamente os mesmos dados e a mesma partição:</p>
<ul>
<li><b>Angle embedding (ZZFeatureMap, reps=2).</b> A referência do enunciado, com correlações de segunda
ordem entre sensores. Avaliado também com reps=1 e com emaranhamento completo.</li>
<li><b>PauliFeatureMap {Z, ZZ, ZZZ}.</b> Acrescenta termos de terceira ordem.</li>
<li><b>Fourier Feature Map.</b> Construção própria: camadas de rotações R<sub>z</sub> e R<sub>y</sub> com
frequências harmônicas (1×, 2×, 4×) intercaladas com CNOTs. O kernel resultante é uma série de Fourier
truncada nas diferenças (x − x′), o que a torna adequada a sinais de vibração, periódicos por natureza.</li>
<li><b>Amplitude encoding (RawFeatureVector).</b> Codifica 16 componentes principais nas amplitudes de
4 qubits — densidade de informação máxima, ao custo de uma preparação de estado exata.</li>
</ul>""")
fm = fm_tab[["modelo","AUC","F1","profundidade","n_portas","tempo_treino_s","tempo_inferencia_ms_amostra"]].copy()
fm.columns = ["Feature map","AUC-ROC","F1-score","Profundidade","Portas","Treino (s)","Inferência (ms/am.)"]
H.append(T(fm, "Comparação de quantum feature maps no Cenário 1 (QSVC híbrido, 4 qubits, 1.000 janelas "
              "de treino). Profundidade e número de portas medidos após transpilação para a base "
              "{u, cx}.", casas=4,
           destaque=["Amplitude Encoding (RawFeatureVector, 16 comp.)"],
           destaque_verde=["Fourier Feature Map (reps=2)"]))
melhor_fm = fm_tab.sort_values("AUC", ascending=False).iloc[0]
amp = bus(CA["feature_maps"], "Amplitude Encoding (RawFeatureVector, 16 comp.)")
zz1 = bus(CA["feature_maps"], "ZZFeatureMap (reps=1, linear)")
four = bus(CA["feature_maps"], "Fourier Feature Map (reps=2)")
H.append(F("s2_feature_maps.png",
  "AUC-ROC e F1-score por feature map. As quatro variantes de codificação angular ficam num intervalo "
  "de 0,003 de AUC; o amplitude encoding é o único claramente inferior."))
H.append(F("s2_custo_feature_maps.png",
  "Custo de preparação de estado versus desempenho. O Fourier Feature Map atinge o topo do desempenho "
  "com a menor profundidade de circuito — a combinação mais favorável para execução futura em hardware "
  "real.", "72%"))
H.append(f"""
<p><b>Leitura dos resultados.</b> Três conclusões práticas:</p>
<ul>
<li><b>O ganho de expressividade satura rapidamente.</b> ZZFeatureMap com uma repetição
(AUC {n(zz1['AUC'])}, profundidade {zz1['profundidade']}) empata com todas as variantes mais profundas.
Dobrar as repetições ou usar emaranhamento completo apenas aumenta a profundidade — de
{zz1['profundidade']} para {bus(CA['feature_maps'],'ZZFeatureMap (reps=2, full)')['profundidade']} — sem
retorno mensurável. O PauliFeatureMap com termos de terceira ordem chega a
{bus(CA['feature_maps'],'PauliFeatureMap (Z,ZZ,ZZZ reps=2)')['profundidade']} de profundidade para
entregar AUC {n(bus(CA['feature_maps'],'PauliFeatureMap (Z,ZZ,ZZZ reps=2)')['AUC'])}.</li>
<li><b>O Fourier Feature Map é o melhor custo-benefício.</b> AUC de {n(four['AUC'])} com apenas
{four['profundidade']} de profundidade e {four['n_portas']} portas — o menor circuito entre os
competitivos. Em hardware NISQ, onde o erro acumula com a profundidade, essa diferença é decisiva.</li>
<li><b>O amplitude encoding não compensa.</b> Apesar de comprimir 16 componentes principais em 4 qubits,
entrega AUC de {n(amp['AUC'])} e F1 de {n(amp['F1'])} — o pior resultado do grupo. A explicação é dupla:
a normalização de estado destrói a informação de módulo do vetor (só a direção é preservada) e a
preparação exata exige um circuito de profundidade {amp['profundidade']}, sem parametrização eficiente.
A densidade de informação é real, mas o kernel resultante é essencialmente o cosseno do ângulo entre
vetores — menos informativo que o kernel de segunda ordem do ZZFeatureMap.</li>
</ul>
<p>A configuração adotada no benchmarking é o <b>ZZFeatureMap com reps=2 e emaranhamento linear</b>, por
ser a referência explicitamente pedida pelo enunciado e estar estatisticamente empatada com a melhor
alternativa (diferença de {n(abs(melhor_fm['AUC']-bus(CA['feature_maps'],'ZZFeatureMap (reps=2, linear)')['AUC'])*100,2)} ponto percentual de AUC).</p>""")

# ===================================================== 4. BENCHMARKING
H.append('<h1 class="sec">4. Benchmarking e métricas</h1>')
H.append(kpis([
    ("F1 macro · cen. 1 · clássico", n(c1_cls["f1_macro"]), "Random Forest", ""),
    ("F1 macro · cen. 1 · híbrido", n(c1_hib["f1_macro"]), f"AUC {n(c1_hib['auc_roc'],4)}", "v"),
    ("F1 macro · cen. 1 · quântico puro", n(c1_qtc["f1_macro"]), f"AUC {n(c1_qtc['auc_roc'],4)}", "q"),
    ("Ganho do híbrido sobre o quântico puro",
     f"+{n((c1_hib['f1_macro']-c1_qtc['f1_macro'])*100,1)} p.p.", "F1-score macro", "v")]))
H.append(f"""
<p>Três famílias de modelos são comparadas nos dois cenários, todas treinadas no <b>mesmo subconjunto de
{mil(cfg['n_treino_pareado'])} janelas</b> — comparação pareada — e avaliadas nas mesmas
{mil(cfg['n_teste'])} janelas dos ciclos 7 e 8:</p>
<ul>
<li><b>Clássico:</b> SVM-RBF, Random Forest e rede neural MLP sobre os 72 descritores.</li>
<li><b>Híbrido:</b> os mesmos 72 descritores → PCA(4) → SMOTE → codificação angular → QSVC.</li>
<li><b>Quântico puro:</b> as 9 leituras instantâneas → PCA(4) → SMOTE → codificação angular → QSVC.
É o equivalente direto do pipeline do Sprint 1, incluído para isolar a contribuição da etapa clássica.</li>
</ul>
<p>Para referência de teto, cada modelo clássico foi também treinado com o conjunto de treino completo
({mil(cfg['n_treino_completo'])} janelas).</p>

<h2>4.1 Cenário 1 — detecção de anomalias</h2>""")
cols = ["modelo","acuracia","precisao_macro","recall_macro","f1_macro","auc_roc",
        "tempo_treino_s","tempo_inferencia_ms_amostra"]
nom = ["Modelo","Acurácia","Precisão macro","Recall macro","F1 macro","AUC-ROC","Treino (s)","Inferência (ms/am.)"]
t1 = pd.DataFrame(C1)[cols].copy(); t1.columns = nom
H.append(T(t1, "Benchmark completo do Cenário 1. As três primeiras linhas e as duas seguintes usam o "
              "mesmo conjunto pareado de 1.000 janelas; as três últimas mostram o teto dos modelos "
              "clássicos com o treino completo.", casas=4,
           destaque_verde=["Híbrido: features clássicas + QSVC"],
           destaque=["Quântico puro: leitura instantânea + QSVC"]))
H.append(f"""
<p>A leitura mais importante da tabela não é a comparação entre clássico e quântico, e sim entre as duas
variantes quânticas. <b>O ramo híbrido supera o quântico puro em
{n((c1_hib['f1_macro']-c1_qtc['f1_macro'])*100,1)} pontos percentuais de F1-score macro</b>
({n(c1_hib['f1_macro'])} contra {n(c1_qtc['f1_macro'])}) e em
{n((c1_hib['auc_roc']-c1_qtc['auc_roc'])*100,2)} pontos de AUC-ROC, com custo de treinamento praticamente
idêntico ({n(c1_hib['tempo_treino_s'],1)}&nbsp;s contra {n(c1_qtc['tempo_treino_s'],1)}&nbsp;s). Isso
confirma a hipótese que motivou a arquitetura: <b>a limitação estava na representação de entrada, não no
classificador quântico</b>.</p>
<p>Contra o melhor clássico do conjunto pareado — o
{MELHOR_CLS1['modelo'].replace(' (clássico)','')}, com F1 macro de {n(MELHOR_CLS1['f1_macro'])} —, o
híbrido fica {n(abs(MELHOR_CLS1['f1_macro']-c1_hib['f1_macro'])*100,1)} pontos percentuais de F1 e
{n(abs(MELHOR_CLS1['auc_roc']-c1_hib['auc_roc'])*100,2)} pontos de AUC atrás. A diferença é menor que a
observada no Sprint 1 em termos relativos, mas continua a favor do clássico.</p>

<h2>4.2 Cenário 2 — predição de manutenção</h2>""")
t2 = pd.DataFrame(C2)[cols].copy(); t2.columns = nom
H.append(T(t2, "Benchmark completo do Cenário 2 (três classes). A AUC-ROC é a média macro one-vs-rest.",
           casas=4, destaque_verde=["Híbrido: features clássicas + QSVC"],
           destaque=["Quântico puro: leitura instantânea + QSVC"]))
CL = cfg["classes_cen2"]
ABREV = {"Random Forest (clássico)": "Random Forest", "Gradient Boosting (clássico)": "Gradient Boosting",
         "Rede Neural MLP (clássico)": "MLP", "Híbrido: features clássicas + QSVC": "Híbrido (QSVC)",
         "Quântico puro: leitura instantânea + QSVC": "Quântico puro"}
por = []
for nome, ab in ABREV.items():
    r = bus(C2, nome)
    for c in CL:
        pc = r["por_classe"][c]
        por.append({"Modelo": ab, "Classe": ("crítico" if c == "critico" else c),
                    "Precisão": pc["precision"], "Recall": pc["recall"],
                    "F1-score": pc["f1-score"], "Suporte": int(pc["support"])})
H.append(T(pd.DataFrame(por), "Precisão, recall e F1-score <b>por classe</b> para os cinco modelos do "
              "Cenário 2, conforme exigido pelo enunciado. O padrão que separa o híbrido dos clássicos "
              "está na classe “alerta”: recall de "
              f"{n(c2_hib['por_classe']['alerta']['recall'])} contra "
              f"{n(c2_cls['por_classe']['alerta']['recall'])} do Random Forest, com precisão menor "
              f"({n(c2_hib['por_classe']['alerta']['precision'])} contra "
              f"{n(c2_cls['por_classe']['alerta']['precision'])}).", casas=4,
           destaque_verde=["Híbrido (QSVC)"], destaque=["Quântico puro"]))
H.append(f"""
<p>O Cenário 2 traz o resultado mais interessante do sprint, e ele exige leitura cuidadosa. Em
F1-score macro o clássico vence ({n(c2_cls['f1_macro'])} contra {n(c2_hib['f1_macro'])}); em <b>recall
macro os dois praticamente empatam</b> ({n(c2_cls['recall_macro'])} do Random Forest contra
{n(c2_hib['recall_macro'])} do híbrido — diferença de
{n(abs(c2_cls['recall_macro']-c2_hib['recall_macro'])*100,2)} ponto percentual, dentro do desvio entre
folds medido na seção&nbsp;4.3). A diferença real aparece <b>por classe</b>: na classe “alerta”, o
híbrido recupera {pct(c2_hib['por_classe']['alerta']['recall'])} das janelas contra
{pct(c2_cls['por_classe']['alerta']['recall'])} do Random Forest — <b>+{n((c2_hib['por_classe']['alerta']['recall']-c2_cls['por_classe']['alerta']['recall'])*100,1)}
pontos percentuais</b> na classe que dá tempo de reação, porque é ela que antecede o estado crítico.</p>
<p>O preço é igualmente claro: a precisão em “alerta” cai de
{n(c2_cls['por_classe']['alerta']['precision'])} para {n(c2_hib['por_classe']['alerta']['precision'])},
ou seja, o híbrido gera aproximadamente o dobro de alarmes falsos nessa classe, e perde recall na
classe “crítico” ({n(c2_hib['por_classe']['critico']['recall'])} contra
{n(c2_cls['por_classe']['critico']['recall'])}). <b>A escolha entre os dois não é técnica, e sim
econômica:</b> depende da razão entre o custo de uma inspeção desnecessária e o custo de uma parada
não planejada. Com o custo médio de parada estimado em US$&nbsp;260&nbsp;mil por hora, a assimetria
favorece o modelo de maior recall em “alerta” — mas essa é uma decisão que cabe à engenharia de
manutenção da FORZY, e não ao modelo.</p>
<p>O quântico puro colapsa ({n(c2_qtc['f1_macro'])} de F1 macro, acurácia de
{n(c2_qtc['acuracia'])}): sem os descritores de tendência e de frequência, quatro componentes de nove
leituras instantâneas não distinguem “alerta” de “crítico”, porque a diferença entre essas classes é
essencialmente de <i>trajetória</i>, não de estado.</p>

<h2>4.3 Escalabilidade de 200 a mais de 5.000 amostras</h2>""")
ec = esc.copy()
ec.columns = [c.replace("_"," ").replace("n treino","Treino (n)").replace("Hibrido QSVC","Híbrido QSVC") for c in ec.columns]
tab_esc = pd.DataFrame({
    "Treino (n)": esc["n_treino"],
    "AUC — SVM-RBF": esc["SVM-RBF_AUC"], "AUC — Random Forest": esc["RandomForest_AUC"],
    "AUC — MLP": esc["MLP_AUC"], "AUC — híbrido QSVC": esc["Hibrido_QSVC_AUC"],
    "Treino híbrido (s)": esc["Hibrido_QSVC_tempo_s"], "Treino RF (s)": esc["RandomForest_tempo_s"]})
H.append(T(tab_esc, "Escalabilidade no Cenário 1. O tempo de treino do QSVC cresce de forma quadrática "
              "com o número de amostras, enquanto o dos modelos clássicos cresce de forma praticamente "
              "linear.", casas=4))
H.append(f"""
<p>O ponto de <b>mais de 5.000 amostras</b> exigido pelo enunciado foi medido separadamente. Como o
ciclo 8 concentra 1.896 das 5.888 janelas, deixá-lo de fora limitaria o treino a 3.992 amostras; usa-se
então o <b>ciclo {p5['ciclo_holdout']} como hold-out</b> — que contém o regime de anomalia
multivariada, garantindo positivos no teste —, o que eleva o treino a <b>{mil(p5['n_treino'])}
janelas</b> contra {mil(p5['n_teste'])} de teste: o híbrido QSVC atinge AUC de <b>{n(p5['Hibrido_QSVC_AUC'])}</b> em
<b>{n(p5['Hibrido_QSVC_tempo_s'],0)}&nbsp;s</b> de treinamento, contra
<b>{n(p5['RandomForest_AUC'])}</b> em {n(p5['RandomForest_tempo_s'],1)}&nbsp;s do Random Forest. O desempenho do híbrido
<b>satura cedo</b>: sobe de {n(_h_auc[0])} com 200 amostras para {n(_h_auc[1])} com 500 e depois
oscila dentro de {n((max(_h_auc[1:])-min(_h_auc[1:]))*1000,2)} milésimos de AUC até
{mil(esc.iloc[-1]['n_treino'])} amostras — a variação após as primeiras 500 janelas está inteiramente
dentro do desvio entre folds medido adiante ({n(gkf['AUC_desvio'].max(),4)}). O custo, ao contrário,
não satura: cresce de {n(esc.iloc[0]['Hibrido_QSVC_tempo_s'],1)}&nbsp;s para
{n(esc.iloc[-1]['Hibrido_QSVC_tempo_s'],0)}&nbsp;s no mesmo intervalo, um fator de
{n(esc.iloc[-1]['Hibrido_QSVC_tempo_s']/max(esc.iloc[0]['Hibrido_QSVC_tempo_s'],1e-9),0)}×. <b>É o
argumento mais forte a favor de limitar o conjunto de treino do ramo quântico</b>, decisão adotada na
exportação de modelos para o Sprint 3.</p>""")
H.append(F("s2_escalabilidade.png",
  "Curvas de aprendizado dos <b>dois cenários</b> e custo de treinamento em função do volume de dados. "
  "À direita, a separação entre a curva do híbrido e as clássicas cresce com o volume — é a assinatura "
  "da complexidade O(n²) da matriz de kernel. No painel central, o QSVC multiclasse não é avaliado "
  "acima de 2.000 amostras porque o custo se torna proibitivo."))
tab_esc2 = pd.DataFrame(EN.get("escalabilidade_cenario2", []))
if len(tab_esc2):
    t2e = pd.DataFrame({"Treino (n)": tab_esc2["n_treino"],
                        "F1 macro — Random Forest": tab_esc2["RandomForest_F1m"],
                        "F1 macro — MLP": tab_esc2["MLP_F1m"],
                        "F1 macro — híbrido QSVC": tab_esc2["Hibrido_QSVC_F1m"],
                        "Treino híbrido (s)": tab_esc2["Hibrido_QSVC_tempo_s"]})
    H.append(T(t2e, "Escalabilidade no Cenário 2 (predição de manutenção). O ramo híbrido não foi "
                  "avaliado acima de 2.000 amostras: o QSVC multiclasse mantém vetores de suporte por "
                  "par de classes, e o custo cresce mais rápido que no cenário binário.", casas=4))
g = gkf.copy(); g.columns = ["Modelo","Folds","Treino médio (n)","AUC média","Desvio AUC","F1 média","Desvio F1"]
H.append(T(g, f"Validação cruzada por grupo (GroupKFold nos 8 ciclos de produção) para os modelos "
             f"clássicos, com {mil(gkf['n_treino_medio'].mean())} janelas de treino por fold, em média. "
             f"O desvio entre folds — no máximo {n(gkf['AUC_desvio'].max(),4)} de AUC e "
             f"{n(gkf['F1_desvio'].max(),4)} de F1 — é a melhor estimativa disponível da incerteza das "
             "métricas deste relatório e serve de régua para julgar quais diferenças são "
             "significativas.", casas=4))
H.append(caixa("nota", "Por que a validação cruzada não foi repetida para o ramo quântico",
  f"Cada fold do GroupKFold treina com aproximadamente 5.150 janelas, que após o SMOTE chegam a cerca de "
  f"8.300. A matriz de kernel correspondente tem cerca de 69 milhões de entradas; extrapolando o tempo "
  f"medido ({n(esc.iloc[-1]['Hibrido_QSVC_tempo_s'],0)}&nbsp;s para "
  f"{mil(esc.iloc[-1]['n_treino'])} amostras, com escala quadrática), oito folds custariam mais de duas "
  "horas de simulação. Essa impossibilidade prática <b>é ela própria um resultado</b> de viabilidade "
  "industrial e está incorporada à discussão da seção 5.3."))

H.append(f"""
<h2>4.4 Robustez a ruído e a dados adversariais</h2>
<p>Aqui os modelos finalmente se separam — e não na direção que a intuição sugeriria. Sobre as
{rob_cls['n_adversariais']} janelas adversariais do conjunto de teste — anomalias reais cuja assinatura
instantânea foi mascarada até a faixa de operação normal —, o modelo clássico recupera
<b>{pct(rob_cls['recall_anomalias_adversariais'])}</b> delas, o híbrido detecta
{pct(rob_hib['recall_anomalias_adversariais'])} e o quântico puro, apenas
{pct(rob_qtc['recall_anomalias_adversariais'])}.</p>""")
tr = pd.DataFrame([
    {"Modelo": r["modelo"].replace("Híbrido: features clássicas + ","Híbrido — ").replace("Quântico puro: leitura instantânea + ","Quântico puro — "),
     "Recall (anomalias visíveis)": r["recall_anomalias_visiveis"],
     "Recall (adversariais)": r["recall_anomalias_adversariais"],
     "AUC (SNR ≤ 17 dB)": r["auc_snr_baixo"], "AUC (SNR ≥ 23 dB)": r["auc_snr_alto"],
     "F1 (SNR ≤ 17 dB)": r["f1_snr_baixo(<=17dB)"]} for r in rob])
H.append(T(tr, "Robustez no Cenário 1. O recall sobre anomalias adversariais é a métrica mais dura do "
              "sprint: mede quantas falhas mascaradas o modelo ainda encontra.", casas=4))
H.append(F("s2_robustez.png",
  "Comparação direta entre recall em anomalias visíveis, recall em anomalias adversariais e AUC em "
  "janelas de baixo SNR.", "78%"))
H.append(F("s2_degradacao_ruido.png",
  "Degradação da AUC-ROC sob injeção controlada de ruído gaussiano no conjunto de teste, em frações do "
  "desvio-padrão de cada característica. A inclinação das curvas mede a fragilidade de cada abordagem "
  "a uma instrumentação pior do que a do treinamento.", "72%"))
d0 = degr.iloc[0]; dmax = degr.iloc[-1]
col_cls = "Clássico (Random Forest)"; col_hib = "Híbrido (features + QSVC)"
H.append(f"""
<p>Na injeção controlada de ruído, a AUC do modelo clássico cai de {n(d0[col_cls])} para
{n(dmax[col_cls])} quando o ruído atinge metade do desvio-padrão de cada característica — perda de
{n((d0[col_cls]-dmax[col_cls])*100,1)} pontos percentuais. O híbrido cai de {n(d0[col_hib])} para
{n(dmax[col_hib])}, perda de {n((d0[col_hib]-dmax[col_hib])*100,1)} pontos. </p>

<h2>4.5 Impacto do ruído NISQ sobre o kernel quântico</h2>
<p>Todos os números anteriores vêm de simulação por vetor de estado — kernel exato, sem ruído. Para
antecipar o comportamento em hardware, aplicamos ao kernel dois efeitos que dominam o regime NISQ:
<b>ruído de amostragem</b> (estimativa da fidelidade com número finito de shots, modelada por
amostragem binomial) e <b>despolarização global</b>, modelo padrão para fidelity kernels em hardware
ruidoso: <i>K<sub>ruidoso</sub> = (1 − p)·K<sub>ideal</sub> + p/2<sup>n</sup></i>.</p>""")
piv = nisq.pivot(index="p_despolarizacao", columns="shots", values="AUC")
ordem_sh = [c for c in ["128","512","2048","8192","exato (statevector)"] if c in [str(x) for x in piv.columns]]
piv2 = piv.copy(); piv2.columns = [str(c) for c in piv.columns]
piv2 = piv2[[c for c in ["128","512","2048","8192","exato (statevector)"] if c in piv2.columns]]
piv2 = piv2.reset_index()
piv2["p_despolarizacao"] = piv2["p_despolarizacao"].map(lambda v: f"{v:.2f}".replace(".", ","))
piv2.columns = ["Despolarização p"] + [("exato (statevector)" if c=="exato (statevector)" else f"{c} shots")
                                       for c in piv2.columns[1:]]
H.append(T(piv2, "AUC-ROC do QSVC híbrido sob ruído NISQ simulado. Cada célula corresponde a um "
               "retreinamento completo do SVM sobre a matriz de kernel ruidosa.", casas=4))
H.append(F("s2_ruido_nisq.png",
  f"Mapa de calor do impacto NISQ (escala de cor ajustada à faixa observada, entre {n(NISQ_MIN,4)} e "
  f"{n(NISQ_MAX,4)}). Todas as 25 configurações permanecem acima de 0,99 de AUC-ROC; a variação "
  "residual concentra-se na coluna de 128 shots, e não nas linhas de despolarização.", "76%"))
lin0 = nisq[(nisq.p_despolarizacao==0.0)]
n128 = float(lin0[lin0.shots.astype(str)=="128"]["AUC"].iloc[0])
nex = float(lin0[lin0.shots.astype(str)=="exato (statevector)"]["AUC"].iloc[0])
lin20 = nisq[(nisq.p_despolarizacao==0.20) & (nisq.shots.astype(str)=="exato (statevector)")]
p20 = float(lin20["AUC"].iloc[0])
pior = nisq.sort_values("AUC").iloc[0]
H.append(f"""
<p>Três leituras, e a primeira delas contraria a expectativa inicial:</p>
<ul>
<li><b>O impacto é pequeno nesta escala de circuito.</b> A pior das 25 configurações testadas
(p&nbsp;=&nbsp;{n(float(pior['p_despolarizacao']),2)} com {pior['shots']} shots) entrega AUC-ROC de
{n(float(pior['AUC']))} contra {n(nex)} do kernel exato — perda de
{n(abs(nex-float(pior['AUC']))*100,2)} ponto percentual. Para um circuito de 4 qubits e profundidade
{bus(CA['feature_maps'],'ZZFeatureMap (reps=2, linear)')['profundidade']}, o ruído NISQ modelado
<b>não é o obstáculo</b> à migração para hardware.</li>
<li><b>Entre os dois efeitos, o ruído de amostragem é o dominante.</b> Reduzir de kernel exato para 128
shots custa {n(abs(nex-n128)*100,2)} ponto percentual de AUC ({n(nex)} → {n(n128)}), enquanto elevar a
despolarização global de 0 a 0,20 mantendo o kernel exato custa {n(abs(nex-p20)*100,2)} ponto
({n(nex)} → {n(p20)}). A razão é geométrica: a despolarização global aplica uma transformação afim
uniforme a toda a matriz de kernel, que o SVM absorve reescalando a margem — o que destrói um
classificador de kernel é o ruído <i>não uniforme</i>, não o uniforme.</li>
<li><b>A restrição real é de orçamento, não de fidelidade.</b> Uma matriz de kernel de 1.578 amostras
exige cerca de 1,24 milhão de avaliações de fidelidade; a 2.048 shots cada, isso representa
aproximadamente 2,5 bilhões de execuções de circuito só para o treinamento. Em hardware compartilhado,
com latência de fila, esse é o número que inviabiliza a migração — e não a qualidade dos qubits.</li>
</ul>""")
# ===================================================== 5. VISUALIZAÇÃO E ANÁLISE
H.append('<h1 class="sec">5. Visualização e análise dos resultados</h1>')
H.append(F("s2_roc_cenario1.png",
  "Curvas ROC sobrepostas de todos os modelos do Cenário 1 — clássico, híbrido e quântico puro. A "
  "separação visível entre a curva do quântico puro e as demais, na região de baixo FPR, é o efeito da "
  "ausência de descritores de tendência e de frequência.", "72%"))
H.append(F("s2_barras_f1_auc.png",
  "F1-score macro e AUC-ROC por modelo e cenário. No Cenário 2, a AUC do quântico puro cai de forma "
  "muito mais acentuada que o F1, indicando que o modelo perde a capacidade de ordenar o risco, e não "
  "apenas de classificar."))
def _perfil_erros(modelo):
    """Decompõe os erros do Cenário 2 nos três modos operacionalmente distintos."""
    m = np.array(bus(C2, modelo)["matriz_confusao"], dtype=int)
    ia, ic, ino = CL.index("alerta"), CL.index("critico"), CL.index("normal")
    tot = int(m.sum() - np.trace(m))
    return {"total": tot,
            "alerta_critico": int(m[ia, ic] + m[ic, ia]),
            "falha_para_normal": int(m[ia, ino] + m[ic, ino]),
            "normal_para_falha": int(m[ino, ia] + m[ino, ic])}

_pe_cls = _perfil_erros("Random Forest (clássico)")
_pe_hib = _perfil_erros("Híbrido: features clássicas + QSVC")
_pe_qtc = _perfil_erros("Quântico puro: leitura instantânea + QSVC")
_p = lambda d, k: pct(d[k] / max(d["total"], 1))
H.append(F("s2_matrizes_confusao.png",
  "As seis matrizes de confusão normalizadas exigidas: três modelos (clássico, híbrido e quântico puro) "
  "× dois cenários. No Cenário 2, os três erram de maneiras qualitativamente diferentes. O clássico "
  f"concentra {_p(_pe_cls,'alerta_critico')} dos seus {_pe_cls['total']} erros na confusão entre "
  "“alerta” e “crítico” — a mais benigna, porque ambas disparam intervenção. O híbrido divide os erros: "
  f"{_p(_pe_hib,'alerta_critico')} nessa mesma confusão e {_p(_pe_hib,'normal_para_falha')} em janelas "
  "normais classificadas como falha, isto é, alarmes falsos. O quântico puro é dominado por esse "
  f"segundo modo ({_p(_pe_qtc,'normal_para_falha')} dos erros), o que explica sua precisão baixa. O "
  "modo perigoso — falha classificada como operação normal — é minoritário nos três "
  f"({_p(_pe_cls,'falha_para_normal')}, {_p(_pe_hib,'falha_para_normal')} e "
  f"{_p(_pe_qtc,'falha_para_normal')} respectivamente)."))
H.append(F("s2_custo_beneficio.png",
  "Dispersão tempo de treinamento × AUC-ROC no Cenário 1. Os modelos clássicos ocupam o canto superior "
  "esquerdo — alto desempenho a baixo custo, que é a região desejável. O híbrido fica no canto superior "
  "direito: mesmo patamar de AUC, três ordens de grandeza a mais de tempo. O quântico puro fica à "
  "direita e abaixo, pagando o mesmo custo por um desempenho menor.", "70%"))
H.append(f"""
<h2>5.1 Em qual cenário o modelo híbrido apresenta maior vantagem?</h2>
<p>No <b>Cenário 2 — predição de manutenção</b>, e por dois motivos independentes.</p>
<p>O primeiro é que, na detecção de anomalias, o problema é quase resolvido por qualquer modelo
razoável — todos os clássicos do conjunto pareado ficam em
{n(min(r['auc_roc'] for r in BM['cenario1'] if r['familia']=='classico'),4)} de AUC-ROC ou acima —, de
modo que não sobra margem para o híbrido demonstrar vantagem: ele fica
{n(abs(MELHOR_CLS1['f1_macro']-c1_hib['f1_macro'])*100,1)} pontos de F1 macro atrás do melhor clássico
({MELHOR_CLS1['modelo'].replace(' (clássico)','')}). Na predição de manutenção o problema é genuinamente mais difícil
(F1 macro do melhor clássico: {n(MELHOR_CLS2['f1_macro'])}) e existe espaço de diferenciação: o híbrido
empata em recall macro ({n(c2_hib['recall_macro'])} contra {n(c2_cls['recall_macro'])}) e <b>supera o
clássico em {n((c2_hib['por_classe']['alerta']['recall']-c2_cls['por_classe']['alerta']['recall'])*100,1)}
pontos percentuais no recall da classe “alerta”</b>, a que sustenta a antecipação da intervenção.</p>
<p>O segundo motivo é a contribuição isolada da hibridização. O ganho do ramo híbrido sobre o quântico
puro é de <b>+{n((c2_hib['f1_macro']-c2_qtc['f1_macro'])*100,1)} pontos</b> de F1 macro no Cenário 2
contra <b>+{n((c1_hib['f1_macro']-c1_qtc['f1_macro'])*100,1)} pontos</b> no Cenário 1 — confirmando que
a extração clássica de características é ainda mais indispensável quando a decisão depende de
tendência temporal, e não apenas do estado instantâneo.</p>

<h2>5.2 Como o ruído e os dados adversariais afetam clássicos e híbridos?</h2>
<p>A resposta contraria a expectativa e é o achado mais instrutivo do sprint: <b>o que determina a
robustez não é o classificador, e sim a representação de entrada</b>.</p>
<p>Sobre as anomalias visíveis, os três modelos têm recall alto e próximo
({n(rob_cls['recall_anomalias_visiveis'])} no clássico, {n(rob_hib['recall_anomalias_visiveis'])} no
híbrido, {n(rob_qtc['recall_anomalias_visiveis'])} no quântico puro). Sobre as adversariais, a
separação é dramática: o clássico detecta <b>{pct(rob_cls['recall_anomalias_adversariais'])}</b>, o
híbrido <b>{pct(rob_hib['recall_anomalias_adversariais'])}</b> e o quântico puro apenas
<b>{pct(rob_qtc['recall_anomalias_adversariais'])}</b> — ou seja, quase três em cada quatro falhas
mascaradas passam despercebidas por este último.</p>
<p>A explicação é o janelamento. O mascaramento atua sobre a <i>leitura instantânea</i>, aproximando-a da
média da operação normal, mas a janela de 15 minutos integra os minutos vizinhos, que não foram
mascarados. Descritores como a inclinação (tendência), a energia em alta frequência e a curtose
<b>enxergam através do disfarce</b>, porque a assinatura da falha sobrevive na dinâmica ainda que
desapareça do valor pontual. Modelos que consomem a janela — clássico e híbrido — recuperam o sinal;
o quântico puro, que consome apenas o instante, é enganado. Isso reforça, por outra via, a conclusão da
seção&nbsp;5.4: o ganho está na etapa clássica de extração, não no circuito.</p>
<p>A diferença de {pct(rob_cls['recall_anomalias_adversariais']-rob_hib['recall_anomalias_adversariais'])}
entre clássico e híbrido tem causa identificável: a projeção em quatro componentes principais descarta
parte da informação que o modelo clássico usa integralmente sobre as 72 características. É o preço da
compressão exigida pelo número de qubits disponível.</p>
<p>Quanto ao ruído de sensor, o quadro é outro. Em faixas de baixo SNR (≤&nbsp;17&nbsp;dB) a AUC do
clássico é {n(rob_cls['auc_snr_baixo'])} e a do híbrido, {n(rob_hib['auc_snr_baixo'])}; em alto SNR
(≥&nbsp;23&nbsp;dB), {n(rob_cls['auc_snr_alto'])} e {n(rob_hib['auc_snr_alto'])}. Ambos são
essencialmente <b>insensíveis ao SNR</b> — o híbrido chega a ser marginalmente melhor no regime ruidoso
—, novamente pelo efeito integrador da janela, que funciona como filtro passa-baixa implícito. O
quântico puro é o único genuinamente exposto: sua AUC cai para {n(rob_qtc['auc_snr_baixo'])} em baixo
SNR.</p>
<p>Há, porém, um detalhe operacional relevante: embora a AUC do híbrido não se degrade, seu
<b>F1-score</b> em baixo SNR cai para {n(rob_hib['f1_snr_baixo(<=17dB)'])}, contra
{n(rob_cls['f1_snr_baixo(<=17dB)'])} do clássico. AUC estável com F1 em queda significa que a
<i>ordenação</i> das amostras continua correta, mas o <i>limiar</i> de decisão deixou de estar
calibrado para aquele regime de ruído. A recomendação prática que decorre disso é direta e barata:
calibrar o limiar por faixa de SNR, em vez de usar um limiar único.</p>

<h2>5.3 O pipeline híbrido é computacionalmente viável em tempo real?</h2>
<p><b>Sim, com folga confortável, para inferência; não, para retreinamento frequente.</b> A inferência do
híbrido custa <b>{n(c1_hib['tempo_inferencia_ms_amostra'],2)}&nbsp;ms por amostra</b>, contra
{n(c1_cls['tempo_inferencia_ms_amostra'],4)}&nbsp;ms do Random Forest — cerca de
{n(c1_hib['tempo_inferencia_ms_amostra']/max(c1_cls['tempo_inferencia_ms_amostra'],1e-9),0)}× mais caro
em termos relativos, mas irrelevante em termos absolutos: com uma leitura por minuto por ativo, um único
núcleo suporta mais de 3.800 ativos simultâneos. O gargalo é o <b>treinamento</b>: a escala O(n²) da
matriz de kernel torna o retreinamento com o dataset completo uma operação de minutos, e com um ano de
telemetria real, de horas. A recomendação operacional decorrente é clara — <b>retreinar o ramo quântico
em lote, fora do caminho crítico, com subamostragem estratificada</b>, e servir a inferência a partir
do modelo congelado.</p>

<h2>5.4 Quais ajustes de arquitetura produziram os maiores ganhos?</h2>
<p>Em ordem decrescente de impacto medido:</p>
<ol>
<li><b>Extração clássica de características antes da etapa quântica:</b>
+{n((c1_hib['f1_macro']-c1_qtc['f1_macro'])*100,1)} pontos de F1 no Cenário 1 e
+{n((c2_hib['f1_macro']-c2_qtc['f1_macro'])*100,1)} pontos no Cenário 2. É, de longe, a mudança mais
determinante — e não envolve nenhuma alteração no circuito quântico.</li>
<li><b>Calibração da faixa de codificação angular:</b>
+{n((CA['faixas'][2]['AUC']-CA['faixas'][0]['AUC'])*100,2)} pontos de AUC ao substituir [−π, π] por
[0, π/2].</li>
<li><b>Escolha do feature map:</b> variação de {n((melhor_fm['AUC']-amp['AUC'])*100,2)} pontos de AUC
entre o melhor (Fourier / ZZ reps=1) e o pior (amplitude encoding). Entre as variantes angulares, o
efeito é desprezível — a profundidade do circuito é a única diferença prática.</li>
<li><b>Número de qubits e profundidade do ansatz:</b> nenhum ganho mensurável. Quatro qubits saturam a
capacidade necessária para este problema, e aumentar a profundidade só piora a perspectiva de execução
em hardware.</li>
</ol>""")
H.append(caixa("achado", "A conclusão de arquitetura do Sprint 2",
  "O ganho veio da <b>hibridização</b>, não do circuito. Todo o esforço investido em feature maps mais "
  "expressivos, mais repetições e mais emaranhamento rendeu variações de menos de meio ponto "
  "percentual de AUC, enquanto acrescentar oito descritores estatísticos e espectrais por sensor antes "
  f"da etapa quântica rendeu {n((c1_hib['f1_macro']-c1_qtc['f1_macro'])*100,1)} pontos de F1. Para a "
  "FORZY, isso significa que o investimento em QML deve ser dirigido à <b>engenharia do pipeline</b>, e "
  "não à sofisticação do circuito."))

# ===================================================== 6. CONCLUSÕES
H.append('<h1 class="sec">6. Conclusões e ponte para o Sprint 3</h1>')
H.append(f"""
<h2>6.1 Síntese</h2>
<ul>
<li>A arquitetura híbrida <b>funciona</b>: eleva o desempenho do ramo quântico em
{n((c1_hib['f1_macro']-c1_qtc['f1_macro'])*100,1)} pontos de F1 no Cenário 1 e
{n((c2_hib['f1_macro']-c2_qtc['f1_macro'])*100,1)} pontos no Cenário 2, sem custo adicional relevante.</li>
<li>O modelo clássico <b>continua à frente</b> no F1 agregado dos dois cenários; o híbrido empata em
recall macro no Cenário 2 e o supera em
{n((c2_hib['por_classe']['alerta']['recall']-c2_cls['por_classe']['alerta']['recall'])*100,1)} pontos
percentuais no recall da classe “alerta”, ao custo de precisão nessa mesma classe.</li>
<li>A robustez a ruído e a dados adversariais é <b>determinada pela etapa clássica de extração</b>, não
pelo classificador. Modelos que operam sobre leitura instantânea são os únicos realmente frágeis.</li>
<li>O custo de inferência é plenamente compatível com o Digital Twin
({n(c1_hib['tempo_inferencia_ms_amostra'],2)}&nbsp;ms por amostra); o custo de treinamento é o
gargalo real.</li>
<li>Em regime NISQ, o <b>orçamento de shots</b> — e não o ruído de porta — é o fator limitante para
este tamanho de circuito.</li>
</ul>
<h2>6.2 O que o Sprint 3 recebe</h2>
<p>São exportados para o serviço de inferência do Sprint 3, com manifesto versionado e semente fixa:
os pipelines híbridos QSVC dos dois cenários, o pipeline quântico puro do Cenário 1, os baselines
clássicos Random Forest e o VQC do Cenário 2 (treinado com subconjunto reduzido, para manter disponível
o ramo variacional). Todos são objetos <code>scikit-learn</code>/<code>imbalanced-learn</code>
serializados, com <code>probability=True</code>, de modo que a API possa devolver nível de confiança
junto com cada diagnóstico.</p>
<h2>6.3 Limitações que permanecem</h2>
<ul>
<li>Os dados continuam sintéticos. O modelo físico é mais rico que o do Sprint 1, mas não substitui
telemetria real.</li>
<li>A incerteza das métricas foi estimada apenas para os modelos clássicos (desvio de
{n(gkf['AUC_desvio'].max(),4)} de AUC entre folds); para o ramo quântico, o custo impediu a validação
cruzada completa.</li>
<li>O ruído NISQ foi modelado analiticamente (despolarização global + amostragem binomial), não
simulado porta a porta com um modelo de ruído de dispositivo real.</li>
<li>Não houve busca sistemática de hiperparâmetros do SVM (C, tolerância) nem calibração de limiar de
decisão orientada por custo assimétrico — ambos com potencial de ganho no recall.</li>
</ul>""")

H.append('<h1 class="sec">7. Referências</h1>')
H.append("""
<p class="ref">BENCHMARKING QUANTUM KERNEL SVM. <b>Benchmarking Quantum Kernel Support Vector Machines
Against Classical Baselines on Tabular Data.</b> arXiv:2604.18837, 2026.</p>
<p class="ref">CHAWLA, N. V. et al. <b>SMOTE: Synthetic Minority Over-sampling Technique.</b> Journal of
Artificial Intelligence Research, v. 16, p. 321–357, 2002.</p>
<p class="ref">HAVLÍČEK, V. et al. <b>Supervised learning with quantum-enhanced feature spaces.</b>
Nature, v. 567, p. 209–212, 2019.</p>
<p class="ref">IBM QUANTUM. <b>Hardware and roadmap.</b> 2026. Disponível em:
https://www.ibm.com/quantum/hardware</p>
<p class="ref">ISO 10816 / ISO 20816. <b>Mechanical vibration — Evaluation of machine vibration by
measurements on non-rotating parts.</b></p>
<p class="ref">LEMAÎTRE, G.; NOGUEIRA, F.; ARIDAS, C. K. <b>Imbalanced-learn: A Python Toolbox to Tackle
the Curse of Imbalanced Datasets in Machine Learning.</b> JMLR, v. 18, 2017.</p>
<p class="ref">RANDALL, R. B. <b>Vibration-based Condition Monitoring.</b> Wiley, 2021.</p>
<p class="ref">SCHULD, M.; SWEKE, R.; MEYER, J. J. <b>Effect of data encoding on the expressive power of
variational quantum machine learning models.</b> Physical Review A, v. 103, 032430, 2021.
(Fundamento do Fourier feature map.)</p>
<p class="ref">THANASILP, S.; WANG, S.; CEREZO, M.; HOLMES, Z. <b>Exponential concentration in quantum
kernel methods.</b> Nature Communications, v. 15, 5200, 2024.</p>
<p class="ref">WANG, X. et al. <b>Towards understanding the power of quantum kernels in the NISQ era.</b>
Quantum, v. 5, 531, 2021.</p>""")

H.append('<h1 class="sec">8. Apêndice — Reprodutibilidade</h1>')
H.append(f"""
<pre class="claro">sprint2/
  src/01_gerar_dataset_v2.py        # 6.000 leituras, 9 sensores, ruído, adversarial, drift
  src/02_visualizar_dataset_v2.py   # caracterização e figuras do dataset
  src/03_features_janelamento.py    # janelamento + 72 descritores + protocolo por ciclo
  src/04_calibracao_quantica.py     # faixa angular e comparação de feature maps
  src/05_benchmark.py               # clássico × híbrido × quântico puro (2 cenários)
  src/06_escalabilidade_ruido.py    # escalabilidade, GroupKFold, ruído, efeito NISQ
  src/07_exportar_modelos.py        # treino final e exportação para o Sprint 3
  data/     forzy_motor_sprint2.csv, dicionario_dados_sprint2.csv/.md, features .npy
  results/  resultados_benchmark_sprint2.json, calibracao_quantica.json,
            escalabilidade_ruido.json, info_features.json, manifesto_modelos.json
  figures/  16 figuras em PNG (140–160 dpi)

# execução (na ordem)
python3 src/01_gerar_dataset_v2.py && python3 src/02_visualizar_dataset_v2.py
python3 src/03_features_janelamento.py && python3 src/04_calibracao_quantica.py
python3 src/05_benchmark.py && python3 src/06_escalabilidade_ruido.py
python3 src/07_exportar_modelos.py</pre>
<p><b>Ambiente:</b> Python 3.11.15, Qiskit 2.5.2, Qiskit Machine Learning 0.9.1, scikit-learn 1.8.0,
imbalanced-learn 0.14.2, NumPy 2.4.4, pandas 3.0.2, SciPy. <b>Semente:</b> 42.
<b>Protocolo:</b> {IF['protocolo_avaliacao']}.
<b>Configuração quântica adotada:</b> ZZFeatureMap(reps=2, entanglement=linear), 4 qubits, faixa
[0, π/2], C&nbsp;=&nbsp;1,0, SMOTE apenas no treino.</p>""")

gerar_pdf("".join(H), SAIDA, "Sprint 2 — Validação e aprimoramento do QML híbrido (FORZY)")
print("PDF gerado:", SAIDA, os.path.getsize(SAIDA)//1024, "KB")
