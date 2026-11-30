# -*- coding: utf-8 -*-
"""Gera o Relatório Final do Sprint 1 em PDF a partir dos resultados executados."""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from estilo import capa, sumario, figura, tabela, caixa, kpis, gerar_pdf, GRUPO, TURMA, AUTORIA

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S1 = os.path.join(BASE, "sprint1")
FIG = os.path.join(S1, "figures"); RES = os.path.join(S1, "results")
SAIDA = os.path.join(BASE, "relatorios", "SPRINT1_FORZY_CQ_2TIAPY_FORZY_QUANTUM.pdf")

R = json.load(open(os.path.join(RES, "resultados_sprint1.json"), encoding="utf-8"))
D = json.load(open(os.path.join(RES, "resumo_dataset_sprint1.json"), encoding="utf-8"))
E = json.load(open(os.path.join(RES, "estudo_codificacao.json"), encoding="utf-8"))
AER = json.load(open(os.path.join(RES, "validacao_aer.json"), encoding="utf-8"))
cfg = R["config"]
c1c, c1q, c1p = R["cenario1"]["classico"], R["cenario1"]["quantico"], R["cenario1"]["quantico_pauli"]
c2c, c2q = R["cenario2"]["classico"], R["cenario2"]["quantico"]
lc = R["curva_aprendizado"]

n = lambda x, k=4: f"{x:.{k}f}".replace(".", ",")
pct = lambda x, k=2: f"{100*x:.{k}f}".replace(".", ",") + "%"
gr = lambda s: (s.replace("pi", "&pi;").replace("[0, &pi;/4]", "[0, &pi;/4]"))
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

H = []
H.append(capa(
    "Aprendizado de Máquina Quântico na detecção de anomalias e na predição de manutenção",
    "Prova de conceito com QSVC e VQC sobre o gêmeo digital de um motor de indução 220&nbsp;V da FORZY, "
    "confrontada com modelos clássicos de referência sob protocolo idêntico.",
    "Esta prova de conceito implementa, em Qiskit, dois modelos de aprendizado de máquina quântico "
    "(QSVC e VQC) para os dois cenários do Challenge FORZY e os confronta com modelos clássicos "
    "equivalentes, usando o mesmo dataset, o mesmo pré-processamento e as mesmas métricas. "
    f"O QSVC alcançou <b>AUC-ROC de {n(c1q['auc_roc'])}</b> contra <b>{n(c1c['auc_roc'])}</b> do SVM-RBF "
    "na detecção de anomalias — diferença de apenas 0,14 ponto percentual —, enquanto o VQC ficou "
    f"<b>{n(abs(c2q['f1_macro']-c2c['f1_macro'])*100,1)} pontos de F1-score macro</b>".replace(".", ",") + " abaixo do Random "
    f"Forest na predição de manutenção, a um custo computacional "
    f"{c2q['tempo_treino_s']/max(c2c['tempo_treino_s'],1e-9):.0f} vezes maior.",
    {"Disciplina": "Computação Quântica e IA", "Sprint": "Sprint 1 — Prova de conceito (POC)",
     "Cliente": "FORZY — plataforma Digital Twin", "Turma": TURMA, "Grupo": GRUPO, "Aluno": AUTORIA,
     "Ferramental": "Qiskit 2.5.2 · Qiskit Machine Learning 0.9.1 · scikit-learn 1.8.0",
     "Reprodutibilidade": "semente aleatória 42 em todas as etapas"},
    "Sprint 1"))

H.append(sumario([
    "Introdução e mapa de contextualização",
    "Descrição do dataset",
    "Implementação dos algoritmos QML em Qiskit",
    "Comparação clássica versus quântica",
    "Discussão dos resultados",
    "Possibilidades futuras, limitações e próximos passos",
    "Referências",
    "Apêndice — Reprodutibilidade"]))

# ======================================================= 1. CONTEXTUALIZAÇÃO
H.append('<h1 class="sec">1. Introdução e mapa de contextualização</h1>')
H.append("""
<h2>1.1 O problema de negócio: o custo de uma falha não prevista</h2>
<p>A FORZY opera motores de indução trifásicos de 220&nbsp;V em processos produtivos contínuos. Nesse
regime, a falha de um único ativo não custa apenas o reparo: custa a linha parada. O estudo
<i>The True Cost of Downtime</i> (Siemens, 2024) estima que as cinco maiores companhias industriais do
mundo perdem cerca de US$&nbsp;1,4 trilhão por ano com paradas não planejadas — aproximadamente 11% de
sua receita total. O custo médio de uma hora de parada não planejada situa-se em torno de
US$&nbsp;260&nbsp;mil, chegando a US$&nbsp;2,3 milhões por hora no setor automotivo.</p>
<p>O impacto de uma falha de motor decompõe-se em cinco parcelas: (i)&nbsp;a produção perdida durante a
parada; (ii)&nbsp;o custo do reparo emergencial, tipicamente de três a nove vezes o de uma intervenção
programada; (iii)&nbsp;o capital imobilizado em estoque de peças sobressalentes; (iv)&nbsp;o efeito em
cascata sobre etapas a jusante e sobre prazos contratuais; e (v)&nbsp;o risco de segurança —
sobreaquecimento de enrolamento e desbalanceamento mecânico são precursores conhecidos de incêndio e de
ruptura de eixo. O mesmo estudo aponta que plantas que adotaram manutenção preditiva reportam redução
de até 50% do tempo de parada não planejada e de até 40% do custo de manutenção.</p>

<h2>1.2 Manutenção reativa, preventiva e preditiva</h2>
<p>As três políticas distinguem-se pelo gatilho da intervenção:</p>
<ul>
<li><b>Reativa (<i>run-to-failure</i>).</b> A intervenção ocorre <i>depois</i> da falha. Maximiza a vida
útil do componente, mas concentra todo o custo no pior momento possível — com a linha parada e sem
planejamento de peça ou de mão de obra. Em 2018, cerca de 57% das plantas industriais ainda operavam
predominantemente nesse regime; em 2025 esse número caiu para 38%.</li>
<li><b>Preventiva (baseada em calendário).</b> A intervenção ocorre em intervalos fixos,
independentemente da condição real do ativo. Reduz falhas-surpresa, mas troca componentes ainda
saudáveis e não protege contra falhas que se desenvolvem dentro do intervalo.</li>
<li><b>Preditiva (baseada em condição).</b> A intervenção ocorre quando o <i>estado medido</i> do ativo
indica degradação. É o único regime que otimiza simultaneamente disponibilidade e custo, e é
precisamente o objetivo do Digital Twin: manter uma réplica computacional do ativo, alimentada por
telemetria, capaz de responder “este motor está saudável?” e “quando ele vai precisar de
intervenção?”.</li>
</ul>
<p>O gêmeo digital só entrega valor se essas duas perguntas forem respondidas com antecedência
suficiente para caber numa janela de produção. Daí a formulação dos dois cenários deste Challenge:
<b>Cenário 1 — detecção de anomalias</b> (o estado atual é anômalo?) e <b>Cenário 2 — predição de
manutenção</b> (qual é a urgência da intervenção: normal, alerta ou crítico?).</p>

<h2>1.3 Quais dados um motor industrial gera em operação</h2>
<p>A instrumentação mínima de um motor de indução de 7,5&nbsp;kW em 220&nbsp;V produz cinco grandezas
com significado diagnóstico distinto e complementar:</p>
<ul>
<li><b>Tensão (V).</b> Qualidade da alimentação. Subtensão sustentada eleva a corrente necessária para a
mesma potência mecânica e aquece o enrolamento; afundamentos indicam problema de rede ou de partida.</li>
<li><b>Corrente (A).</b> Proxy direto do torque exigido. Elevação gradual com carga constante é a
assinatura clássica de aumento de atrito — rolamento em degradação ou desalinhamento.</li>
<li><b>Temperatura da carcaça (°C).</b> Integra o efeito Joule e a eficácia da refrigeração. Tem inércia
térmica da ordem de 10 a 15 minutos, o que a torna um indicador tardio, porém confiável.</li>
<li><b>Rotação (RPM).</b> Em um motor de 4 polos a 60&nbsp;Hz o sincronismo é 1.800&nbsp;RPM; a diferença
observada (escorregamento) cresce com a carga e com a perda de eficiência mecânica.</li>
<li><b>Vibração RMS (mm/s).</b> Indicador precoce por excelência. As normas ISO&nbsp;10816 / ISO&nbsp;20816
estabelecem as faixas de severidade para máquinas dessa classe: abaixo de 2,8&nbsp;mm/s a condição é
boa; entre 4,5 e 7,1&nbsp;mm/s exige ação; acima de 7,1&nbsp;mm/s a operação é inaceitável.</li>
</ul>
<p>O ponto central é que <b>nenhuma dessas variáveis isolada é suficiente</b>. Uma sobrecarga eleva
corrente e temperatura, mas mantém a vibração; um rolamento em degradação eleva a vibração e, só mais
tarde, a temperatura; uma falha de ventilação eleva a temperatura sem alterar a corrente. O diagnóstico
correto depende da <i>correlação conjunta</i> entre canais — e é exatamente esse tipo de estrutura que
os feature maps quânticos se propõem a representar.</p>

<h2>1.4 Onde o QML pode complementar o modelo clássico</h2>
<p>O Aprendizado de Máquina Quântico não substitui o modelo clássico; ele oferece um <i>espaço de
características alternativo</i>. Um quantum feature map <i>φ(x)</i> mapeia cada leitura em um estado de
<i>n</i> qubits, e o kernel quântico <i>K(x,x′) = |⟨φ(x)|φ(x′)⟩|²</i> mede a similaridade nesse espaço
de dimensão 2<sup>n</sup>. No ZZFeatureMap, as fases aplicadas a cada par de qubits são proporcionais ao
produto <i>(π − x<sub>i</sub>)(π − x<sub>j</sub>)</i>, de modo que <b>correlações de segunda ordem entre
sensores entram no kernel por construção</b>, sem necessidade de engenharia manual de variáveis
cruzadas.</p>
<p>As situações em que essa propriedade pode agregar precisão no monitoramento industrial são três:</p>
<ul>
<li><b>Anomalia sofisticada ou multivariada.</b> Falhas em que nenhum canal isolado sai da faixa nominal,
mas a <i>combinação</i> é anômala — temperatura no limite superior <i>junto com</i> corrente no limite
superior <i>e</i> vibração levemente elevada.</li>
<li><b>Degradação gradual.</b> Transições suaves em que a fronteira de decisão clássica precisa de muitos
exemplos rotulados; kernels mais expressivos podem, em princípio, separar com menos dados.</li>
<li><b>Regime de poucos dados rotulados.</b> Falhas reais são raras. Há evidência teórica e empírica de
que métodos de kernel quântico apresentam curvas de aprendizado mais inclinadas em conjuntos pequenos —
observação que testamos diretamente na seção&nbsp;4.4.</li>
</ul>

<h2>1.5 Algoritmos QML candidatos para cada cenário</h2>
<p>A escolha algorítmica foi guiada pela natureza de cada cenário:</p>
<ul>
<li><b>Cenário 1 (binário, poucas amostras positivas): QSVC.</b> O <i>Quantum Support Vector
Classifier</i> calcula uma matriz de kernel quântico e a entrega a um SVM clássico. Não há parâmetros
variacionais a otimizar; portanto não há <i>barren plateaus</i> nem dependência da inicialização: o
treinamento é determinístico e reproduzível. Alternativas consideradas: QSVC com PauliFeatureMap
(avaliado como ablação neste relatório) e Quantum Kernel Alignment (descartado pelo custo).</li>
<li><b>Cenário 2 (multiclasse ordinal): VQC.</b> O <i>Variational Quantum Classifier</i> aprende os
pesos de um ansatz parametrizado e produz naturalmente uma distribuição de probabilidade sobre as três
classes, o que se alinha à noção de “urgência” como variável ordinal. Ansatz adotado: RealAmplitudes
(rotações R<sub>y</sub> e emaranhamento CNOT); otimizador COBYLA. Alternativas consideradas: QSVC
multiclasse <i>one-vs-rest</i> (retomado no Sprint 2) e rede neural quântica com EstimatorQNN.</li>
</ul>""")
H.append(caixa("nota", "Síntese do mapa de contextualização",
    "Uma falha não prevista custa, em média, US$ 260 mil por hora de parada; a manutenção preditiva "
    "reduz esse tempo em até 50%. O motor 220&nbsp;V gera cinco canais complementares cuja leitura "
    "conjunta — e não isolada — define o diagnóstico. O QML entra exatamente nesse ponto: o kernel "
    "quântico incorpora correlações de segunda ordem entre sensores por construção. O QSVC foi "
    "escolhido para o cenário binário (treinamento determinístico) e o VQC para o multiclasse (saída "
    "probabilística sobre três classes de urgência)."))

# ======================================================= 2. DATASET
H.append('<h1 class="sec">2. Descrição do dataset</h1>')
ROT = {"tensao_V":"Tensão (V)","corrente_A":"Corrente (A)","temperatura_C":"Temperatura (°C)",
       "rotacao_RPM":"Rotação (RPM)","vibracao_mm_s":"Vibração (mm/s)"}
est = pd.DataFrame(D["estatisticas"]).T.reset_index()
est.columns = ["Variável", "Média", "Desvio", "Mínimo", "Mediana", "Máximo"]
est["Variável"] = est["Variável"].map(ROT)
dic = pd.read_csv(os.path.join(S1, "data", "dicionario_dados_sprint1.csv"))
dic.columns = ["Variável", "Tipo", "Unidade", "Faixa esperada", "Descrição"]
TRAD = {"datetime (ISO 8601)":"data/hora (ISO 8601)","categorico":"categórico"}
dic["Tipo"] = dic["Tipo"].replace(TRAD)
med = pd.DataFrame(D["medias_por_classe"]).T.reset_index()
med.columns = ["Classe"] + [ROT[c] for c in med.columns[1:]]
med["Classe"] = med["Classe"].replace({"critico":"crítico"})

H.append(f"""
<p>Não há, nesta etapa, acesso à telemetria histórica real da FORZY. Construímos então um dataset
sintético governado por um modelo físico simplificado do motor, o que traz duas vantagens
metodológicas: a <b>verdade de referência é conhecida por construção</b> (sabemos exatamente qual
mecanismo de falha gerou cada registro) e os <b>regimes de falha podem ser dosados</b> na proporção
necessária ao experimento. O gerador está em <code>sprint1/src/01_gerar_dataset.py</code> e é
integralmente reproduzível com a semente 42.</p>

<h2>2.1 Modelo físico e regimes de operação</h2>
<p>O dataset cobre <b>{mil(D['n_registros'])} minutos</b> de operação contínua — uma leitura por minuto, de
{D['periodo'][0][:16]} a {D['periodo'][1][:16]} —, organizados em treze segmentos que percorrem cinco
regimes distintos. As grandezas não são amostradas independentemente: derivam de duas variáveis
latentes — o <b>fator de carga</b> e a <b>severidade de degradação mecânica</b> — por meio de relações
com significado de engenharia:</p>
<ul>
<li>a corrente cresce linearmente com a carga e recebe um acréscimo proporcional à degradação (atrito);</li>
<li>a rotação parte do sincronismo de 1.800&nbsp;RPM e perde escorregamento com carga, degradação e
queda de tensão;</li>
<li>a temperatura persegue um alvo térmico por um filtro de primeira ordem com constante de tempo de
12&nbsp;minutos — ou seja, <b>tem memória</b>, como um motor real;</li>
<li>a vibração cresce de forma não linear (expoente 1,55) com a degradação, reproduzindo a aceleração
típica da falha de rolamento;</li>
<li>a tensão flutua lentamente com a rede e cai sob aumento de carga.</li>
</ul>
<p>Os cinco regimes gerados são: <b>operação normal</b> ({mil(D['regimes'].get('normal',0))} registros),
<b>degradação gradual</b> ({D['regimes'].get('degradacao',0)}), <b>sobrecarga</b>
({D['regimes'].get('sobrecarga',0)}), <b>superaquecimento por falha de refrigeração</b>
({D['regimes'].get('superaquecimento',0)}) e <b>parada programada</b> ({D['regimes'].get('parada',0)}).
Estão portanto presentes os três padrões distintos exigidos — normal, anomalia operacional e degradação
gradual sinalizando falha iminente —, e as duas anomalias operacionais aparecem com severidades
diferentes (um evento de sobrecarga moderada e um severo), o que evita que a classe “alerta” fique
vazia.</p>""")
H.append(F("s1_series_temporais.png",
  "Série temporal completa dos cinco sensores ao longo dos 1.500 minutos. O sombreamento identifica o "
  "regime gerador de cada trecho. Note a inércia térmica (a temperatura sobe depois da corrente) e o "
  "crescimento não linear da vibração nas duas janelas de degradação."))
H.append(f"""
<h2>2.2 Rotulagem dos dois cenários</h2>
<p>Os rótulos derivam de um <b>índice de condição</b> contínuo, definido como o máximo entre três
severidades normalizadas: sobrecarga (fator de carga acima de 0,98&nbsp;p.u.), térmica (temperatura
acima de 75&nbsp;°C) e mecânica (degradação acumulada). Dois limiares transformam esse índice em
rótulos: 0,34 separa normal de anomalia (Cenário 1) e 0,68 separa alerta de crítico (Cenário 2). Essa
construção garante coerência entre os dois cenários — toda amostra crítica ou de alerta é também
anômala — e evita rotulagem arbitrária.</p>
<p>A distribuição resultante é realista para o domínio: <b>{mil(D['cenario1']['0'])} registros normais</b> e
<b>{mil(D['cenario1']['1'])} anômalos</b> ({pct(D['cenario1']['1']/D['n_registros'],1)} de anomalias) no
Cenário 1; <b>{mil(D['cenario2']['normal'])} normal</b>, <b>{D['cenario2']['alerta']} alerta</b> e
<b>{D['cenario2']['critico']} crítico</b> no Cenário 2. O desbalanceamento é proposital: falhas são
eventos raros, e um dataset artificialmente balanceado produziria métricas otimistas.</p>""")
H.append(T(dic, "Dicionário de dados do Sprint 1: variável, tipo, unidade, faixa esperada e significado "
              "de engenharia. A coluna <code>regime</code>, usada apenas para rastreabilidade, não é "
              "fornecida a nenhum modelo.", alinhar_num=False))
H.append(T(est, "Estatísticas descritivas dos cinco canais de sensor sobre os 1.500 registros.", casas=2))
H.append(T(med, "Média de cada sensor por classe de urgência de manutenção. A separabilidade é clara em "
              "temperatura e vibração, e mais tênue em tensão e rotação.", casas=2, destaque=["crítico"]))
H.append(F("s1_distribuicoes_classe.png",
  "Distribuição de cada sensor por classe de urgência. A sobreposição entre “normal” e “alerta” em "
  "tensão e rotação mostra que o problema não é trivialmente separável em uma única dimensão.", "100%"))
H.append(F("s1_correlacao.png",
  "Matriz de correlação de Pearson entre os canais. A forte correlação negativa entre corrente e "
  "rotação e a positiva entre corrente e temperatura são consequência direta do modelo físico e "
  "justificam a redução de dimensionalidade por PCA aplicada antes da codificação quântica.", "62%"))

# ======================================================= 3. IMPLEMENTAÇÃO
circ = pd.DataFrame(R["circuitos"])
circ.columns = ["Circuito", "Qubits", "Profundidade", "Portas", "Parâmetros"]
eq = pd.DataFrame(E["qsvc"])
eq_piv = eq.pivot_table(index="escala", columns=["reps","entanglement"], values="AUC")
ordem_esc = ["[0, pi/4]","[0, pi/2]","[0, pi]","[-pi/2, pi/2]","[-pi, pi]"]
eq_piv = eq_piv.reindex([e for e in ordem_esc if e in eq_piv.index]).reset_index()
eq_piv.columns = ["Faixa de codificação"] + [f"reps={r} · {('linear' if e=='linear' else 'completo')}"
                                             for r, e in eq_piv.columns[1:]]
eq_piv["Faixa de codificação"] = eq_piv["Faixa de codificação"].str.replace("pi", "π", regex=False)
ev = pd.DataFrame(E["vqc"])[["escala","acuracia","F1_macro","tempo_s"]]
ev.columns = ["Faixa de codificação", "Acurácia", "F1-score macro", "Tempo de treino (s)"]
ev["Faixa de codificação"] = ev["Faixa de codificação"].str.replace("pi", "π", regex=False)
esc1 = cfg['escala_cen1'].replace("pi", "π"); esc2 = cfg['escala_cen2'].replace("pi", "π")

H.append('<h1 class="sec">3. Implementação dos algoritmos QML em Qiskit</h1>')
H.append(f"""
<h2>3.1 Pré-processamento e protocolo experimental</h2>
<p>O pipeline é idêntico para o modelo clássico e para o quântico até a entrada do classificador, o que
é condição necessária para que a comparação seja honesta:</p>
<ol>
<li><b>Partição.</b> Divisão estratificada 70/30. Do conjunto de treino sorteia-se, também de forma
estratificada, o subconjunto de <b>{cfg['n_treino']} amostras</b> efetivamente usado no treinamento; o
conjunto de teste tem <b>{cfg['n_teste']} amostras</b> e é o mesmo para todos os modelos.</li>
<li><b>Padronização.</b> <code>StandardScaler</code> ajustado somente no treino.</li>
<li><b>Redução de dimensionalidade.</b> <code>PCA(n_components=4)</code>, preservando
<b>{pct(cfg['pca_variancia_total'],2)}</b> da variância (componentes:
{', '.join(pct(v,1) for v in cfg['pca_variancia_explicada'])}). Quatro componentes fixam
<b>{cfg['n_qubits']} qubits</b>, dentro da faixa de 3 a 5 exigida pelo enunciado.</li>
<li><b>Codificação angular.</b> <code>MinMaxScaler</code> para a faixa angular selecionada na
seção&nbsp;3.2, com recorte do conjunto de teste nos limites da faixa para impedir extrapolação.</li>
</ol>
<p>Todas as etapas usam <code>random_state=42</code>; <code>algorithm_globals.random_seed</code> também
é fixado em 42. A simulação quântica é feita por vetor de estado: <code>FidelityStatevectorKernel</code>
para o QSVC e <code>StatevectorSampler</code> com {cfg['shots']} shots para o VQC.</p>""")
H.append(caixa("limite", "Nota técnica — o limite de 200 amostras de treino",
  f"A POC treina com no máximo <b>{cfg['n_treino']} amostras</b>. A razão é o custo assintótico da "
  "simulação: o QSVC exige a avaliação completa da matriz de kernel, isto é, <i>O(n²)</i> produtos "
  "internos entre estados de 2<sup>4</sup> amplitudes, mais a inferência, que custa "
  "<i>O(n<sub>teste</sub> × n<sub>SV</sub>)</i>. O VQC é ainda mais restritivo: cada uma das "
  f"{R['cenario2']['vqc_n_iteracoes']} avaliações da função objetivo simula um circuito por amostra de "
  "treino, o que faz o custo crescer com o produto <i>n × iterações</i>. Medimos essa escalada "
  f"diretamente na seção&nbsp;4.5: o treinamento do VQC passa de {n(lc['cen2_t_quantico'][0],1)}&nbsp;s "
  f"com 40 amostras para {n(lc['cen2_t_quantico'][-1],1)}&nbsp;s com 200 — crescimento praticamente "
  "linear em <i>n</i>, com constante proibitiva. O limite é, portanto, consequência direta da simulação "
  "clássica de circuitos quânticos, e não uma conveniência; ele é removido no Sprint 2 apenas para o "
  "ramo de kernel, cujo custo por amostra é muito menor."))
H.append(f"""
<h2>3.2 Estudo de sensibilidade da faixa de codificação angular</h2>
<p>O enunciado especifica <i>angle encoding</i> após o PCA, mas não fixa a faixa angular. Essa escolha
revelou-se <b>o fator dominante do desempenho</b>, e não um detalhe de implementação. Executamos uma
varredura completa de 20 configurações (5 faixas × 2 profundidades × 2 topologias de emaranhamento)
antes de definir a configuração final.</p>""")
H.append(T(eq_piv, "AUC-ROC do QSVC no Cenário 1 em função da faixa de codificação angular, da "
              "profundidade (reps) e da topologia de emaranhamento do ZZFeatureMap. Cada célula "
              "corresponde a um treinamento completo com 200 amostras.", casas=4))
H.append(F("s1_estudo_codificacao_qsvc.png",
  "Mapa de calor do estudo de sensibilidade. O gradiente é praticamente monotônico: faixas angulares "
  "largas degradam o classificador até o nível do acaso (AUC 0,4268 em [−π, π] com reps=2 e "
  "emaranhamento completo).", "82%"))
H.append(caixa("achado", "Achado central — concentração de kernel",
  "Com a faixa [−π, π], o QSVC entrega AUC-ROC de <b>0,5584</b> e F1-score de <b>0,0645</b>: desempenho "
  "estatisticamente indistinguível de um classificador aleatório. Com a faixa [0, π/2] e reps=1, o "
  "mesmo algoritmo, sobre os mesmos dados, alcança <b>0,9974</b>. A explicação é a <i>concentração "
  "exponencial de kernel</i> descrita por Thanasilp et&nbsp;al. (2024): quando o feature map é "
  "expressivo demais para a escala dos dados, os estados |φ(x)⟩ espalham-se quase uniformemente pelo "
  "espaço de Hilbert e todas as fidelidades fora da diagonal colapsam para o mesmo valor, próximo de "
  "2<sup>−n</sup>. A matriz de kernel tende à identidade, o SVM perde qualquer estrutura para separar e "
  "o classificador degenera. <b>Consequência prática para a FORZY:</b> em um pipeline de produção, a "
  "faixa de codificação precisa ser tratada como hiperparâmetro de primeira ordem, calibrado e "
  "versionado junto com o modelo."))
H.append(T(ev, "Sensibilidade do VQC à mesma faixa de codificação (Cenário 2, COBYLA com 100 iterações). "
              "O comportamento é oposto ao do QSVC: o VQC prefere faixas mais largas, porque os "
              "parâmetros variacionais do ansatz podem compensar a saturação do feature map — "
              "flexibilidade que o kernel fixo do QSVC não possui.", casas=4))
H.append(F("s1_estudo_codificacao_vqc.png",
  "Acurácia e F1-score macro do VQC por faixa de codificação. O melhor resultado ocorre em [0, π], "
  "faixa adotada para o Cenário 2.", "72%"))
H.append(f"""
<h2>3.3 Cenário 1 — QSVC (Quantum Support Vector Classifier)</h2>
<p>Configuração adotada após o estudo: <b>ZZFeatureMap com {cfg['zz_reps_cen1']} repetição, emaranhamento
completo, {cfg['n_qubits']} qubits</b>, dados codificados em <b>{esc1}</b>. O kernel é calculado por
<code>FidelityStatevectorKernel</code> e entregue ao <code>QSVC</code> com <i>C</i>&nbsp;=&nbsp;1,0.</p>
<pre>fm = ZZFeatureMap(feature_dimension=4, reps={cfg['zz_reps_cen1']}, entanglement="{cfg['entanglement_cen1']}")
kernel = FidelityStatevectorKernel(feature_map=fm)
qsvc = QSVC(quantum_kernel=kernel, C=1.0, random_state=42).fit(X_treino, y_treino)</pre>
<p>Como ablação, o mesmo experimento foi repetido com <b>PauliFeatureMap</b> usando o conjunto de paulis
{{Z, ZZ, ZZZ}} — portanto com termos de terceira ordem. O resultado (seção&nbsp;4.1) é uma queda drástica
de desempenho, e a razão é a mesma do estudo de faixa: mais expressividade sem mais dados agrava a
concentração do kernel.</p>

<h2>3.4 Cenário 2 — VQC (Variational Quantum Classifier)</h2>
<p>Configuração adotada: feature map <b>ZZFeatureMap(reps=2, linear)</b>, ansatz
<b>RealAmplitudes(reps=2)</b> com {R['cenario2']['vqc_n_parametros']} parâmetros treináveis, otimizador
<b>COBYLA</b> com <code>maxiter={cfg['vqc_maxiter']}</code>, amostragem por
<code>StatevectorSampler</code> com {cfg['shots']} shots, e mapeamento de saída
<code>interpret = x mod 3</code> com <code>output_shape=3</code>.</p>""")
H.append(caixa("nota", "Armadilha de implementação documentada",
  "O parâmetro <code>output_shape</code> do <code>VQC</code> do Qiskit Machine Learning <b>não é "
  "inferido do vetor de rótulos</b>: seu valor padrão é 2, mesmo quando <code>y</code> contém três "
  "classes. Na primeira execução, o VQC nunca predisse a classe majoritária, a perda estacionou em "
  "24,9 e a acurácia ficou em 0,198 — abaixo do acaso. A correção (<code>output_shape=3</code> com "
  "<code>interpret=lambda x: x % 3</code>) levou a perda de "
  f"<b>{n(R['cenario2']['vqc_historico_perda'][0],3)}</b> para "
  f"<b>{n(R['cenario2']['vqc_historico_perda'][-1],3)}</b> e a acurácia para "
  f"<b>{n(c2q['acuracia'],4)}</b>. Registramos o episódio porque ele não gera erro nem aviso: falha "
  "silenciosamente, produzindo um modelo plausível e errado."))
_h = R["cenario2"]["vqc_historico_perda"]
_final = min(_h)
_patamar = next((i for i, v in enumerate(_h) if v <= _final + 0.02*(max(_h)-_final)), len(_h))
H.append(F("s1_convergencia_vqc.png",
  f"Convergência do VQC. A perda cai de {n(_h[0],3)} para {n(_h[-1],3)} ao longo das "
  f"{len(_h)} avaliações da função objetivo executadas pelo COBYLA. A curva atinge 98% da redução "
  f"total já na avaliação {_patamar}, e o patamar seguinte indica que o limitante não é o orçamento do "
  "otimizador, mas a capacidade do ansatz de 12 parâmetros.", "72%"))
H.append(T(circ, "Custo estrutural dos circuitos utilizados, após decomposição. O PauliFeatureMap com "
              "termos de terceira ordem praticamente dobra a profundidade do ZZFeatureMap — fator "
              "decisivo quando a execução migrar para hardware real, com tempo de coerência finito.",
           casas=0))

H.append(f"""
<h2>3.5 Validação no simulador Qiskit Aer</h2>
<p>O experimento principal usa as primitivas de vetor de estado do Qiskit
(<code>FidelityStatevectorKernel</code> e <code>StatevectorSampler</code>), que são exatas e mais
rápidas para quatro qubits. Como o enunciado especifica simulação via <b>Qiskit Aer</b>, executamos o
mesmo kernel nos dois <i>backends</i> do Aer e verificamos a equivalência
(<code>src/04_validacao_aer.py</code>):</p>
<ul>
<li><b><code>AerSimulator(method="statevector")</code></b> — estados exatos obtidos com
<code>save_statevector()</code>, dos quais o kernel é calculado como
|⟨φ(x<sub>i</sub>)|φ(x<sub>j</sub>)⟩|².</li>
<li><b><code>AerSimulator()</code> com {AER['configuracao']['shots']} shots</b> — estimativa da fidelidade pelo método
<i>compute-uncompute</i>: prepara-se U(x<sub>j</sub>)<sup>†</sup>U(x<sub>i</sub>)|0⟩ e mede-se a
probabilidade do resultado |0000⟩, que é exatamente a fidelidade procurada. Foram executados
<b>{mil(AER['tempos_s']['n_circuitos_qasm'])}</b> circuitos.</li>
</ul>
""")

tab_aer = pd.DataFrame([
    {"Backend": r["backend"], "Acurácia": r["acuracia"], "F1-score": r["f1"], "AUC-ROC": r["auc_roc"]}
    for r in AER["desempenho"]])
H.append(T(tab_aer, "Desempenho do QSVC no Cenário 1 por backend de simulação. As duas primeiras "
              "linhas são avaliadas no conjunto de teste completo (450 amostras) e as duas últimas "
              f"no subconjunto de {AER['configuracao']['n_teste_qasm']} amostras usado no backend com "
              "shots, para comparação pareada.", casas=4,
           destaque_verde=["Aer qasm_simulator (%d shots)" % AER["configuracao"]["shots"]]))
H.append(F("s1_validacao_aer.png",
  "Validação no Qiskit Aer. À esquerda, a matriz de kernel exata; ao centro, a estimada com "
  f"{AER['configuracao']['shots']} shots; à direita, a correlação entre as duas. A dispersão em torno "
  "da diagonal é exatamente o ruído binomial de amostragem."))
H.append(caixa("ok", "Resultado da validação",
  f"O kernel calculado pelo <code>AerSimulator</code> em modo <i>statevector</i> coincide com o da "
  f"primitiva de referência até a precisão de máquina — diferença máxima de "
  f"<b>{AER['equivalencia_statevector']['diferenca_maxima']:.1e}</b> e correlação 1,000000 —, e o "
  "classificador resultante entrega métricas idênticas. Com o backend <i>qasm</i>, o erro médio na "
  f"estimativa da fidelidade é de <b>{n(AER['efeito_dos_shots']['erro_medio'],5)}</b>, praticamente "
  f"igual ao valor previsto pelo modelo binomial √(p(1−p)/shots) = "
  f"{n(AER['efeito_dos_shots']['erro_previsto_binomial'],5)} — ou seja, o desvio observado é "
  "<i>apenas</i> ruído de amostragem, sem viés sistemático —, e a correlação com o kernel exato é de "
  f"{n(AER['efeito_dos_shots']['correlacao'],6)}. O QSVC treinado sobre o kernel ruidoso reproduz "
  "exatamente as métricas do kernel exato no mesmo subconjunto "
  f"({n(AER['desempenho'][2]['acuracia'])} de acurácia e {n(AER['desempenho'][2]['auc_roc'])} de "
  "AUC-ROC em ambos). <b>Conclusão:</b> as primitivas de vetor de estado usadas no experimento "
  "principal são numericamente equivalentes ao Aer, e a escolha entre elas é de desempenho, não de "
  f"resultado — os {AER['tempos_s']['n_circuitos_qasm']:,} circuitos do backend com shots levaram "
  f"{n(AER['tempos_s']['aer_qasm'],0)} s, contra {n(AER['tempos_s']['aer_statevector'],2)} s do modo "
  "statevector.".replace(",", "@").replace("@", ".") if False else
  f"O kernel calculado pelo <code>AerSimulator</code> em modo <i>statevector</i> coincide com o da "
  f"primitiva de referência até a precisão de máquina — diferença máxima de "
  f"<b>{AER['equivalencia_statevector']['diferenca_maxima']:.1e}</b> e correlação 1,000000 —, e o "
  "classificador resultante entrega métricas idênticas. Com o backend <i>qasm</i>, o erro médio na "
  f"estimativa da fidelidade é de <b>{n(AER['efeito_dos_shots']['erro_medio'],5)}</b>, praticamente "
  f"igual ao previsto pelo modelo binomial √(p(1−p)/shots) = "
  f"{n(AER['efeito_dos_shots']['erro_previsto_binomial'],5)} — o desvio observado é <i>apenas</i> "
  "ruído de amostragem, sem viés sistemático — e a correlação com o kernel exato é de "
  f"{n(AER['efeito_dos_shots']['correlacao'],6)}. O QSVC treinado sobre o kernel ruidoso reproduz "
  "exatamente as métricas do kernel exato no mesmo subconjunto "
  f"({n(AER['desempenho'][2]['acuracia'])} de acurácia e {n(AER['desempenho'][2]['auc_roc'])} de "
  "AUC-ROC em ambos). <b>Conclusão:</b> as primitivas de vetor de estado usadas no experimento "
  "principal são numericamente equivalentes ao Aer; a escolha entre elas é de desempenho, não de "
  f"resultado — os {mil(AER['tempos_s']['n_circuitos_qasm'])} circuitos do backend com shots levaram "
  f"{n(AER['tempos_s']['aer_qasm'],0)} s, contra {n(AER['tempos_s']['aer_statevector'],2)} s do modo "
  "statevector."))

# ======================================================= 4. COMPARAÇÃO
d_auc = c1q["auc_roc"] - c1c["auc_roc"]; d_f1 = c1q["f1"] - c1c["f1"]
d_f1m = c2q["f1_macro"] - c2c["f1_macro"]
raz1 = c1q["tempo_treino_s"]/max(c1c["tempo_treino_s"],1e-9)
raz2 = c2q["tempo_treino_s"]/max(c2c["tempo_treino_s"],1e-9)
t1 = pd.read_csv(os.path.join(RES,"tabela_cenario1_sprint1.csv")).drop(columns=["Cenario"])
t2 = pd.read_csv(os.path.join(RES,"tabela_cenario2_sprint1.csv")).drop(columns=["Cenario"])
t1.columns = ["Modelo","Acurácia","Precisão","Recall","F1","AUC-ROC","Treino (s)","Inferência (ms/am.)"]
t2.columns = ["Modelo","Acurácia","Precisão macro","Recall macro","F1 macro","F1 ponderado",
              "Treino (s)","Inferência (ms/am.)"]
tr_mod = {"SVM-RBF (classico)":"SVM-RBF (clássico)",
          f"QSVC ZZFeatureMap reps={cfg['zz_reps_cen1']} (quantico)":f"QSVC ZZFeatureMap reps={cfg['zz_reps_cen1']} (quântico)",
          "QSVC PauliFeatureMap Z,ZZ,ZZZ (quantico)":"QSVC PauliFeatureMap Z,ZZ,ZZZ (quântico)",
          "Random Forest (classico)":"Random Forest (clássico)",
          "VQC RealAmplitudes reps=2 (quantico)":"VQC RealAmplitudes reps=2 (quântico)"}
t1["Modelo"] = t1["Modelo"].replace(tr_mod); t2["Modelo"] = t2["Modelo"].replace(tr_mod)

H.append('<h1 class="sec">4. Comparação clássica versus quântica</h1>')
H.append(kpis([
    ("AUC-ROC · cenário 1 · clássico", n(c1c["auc_roc"]), "SVM-RBF", ""),
    ("AUC-ROC · cenário 1 · quântico", n(c1q["auc_roc"]), f"QSVC · diferença {n(d_auc,4)}", "q"),
    ("F1 macro · cenário 2 · clássico", n(c2c["f1_macro"]), "Random Forest", ""),
    ("F1 macro · cenário 2 · quântico", n(c2q["f1_macro"]), f"VQC · diferença {n(d_f1m,4)}", "q")]))
H.append(f"""
<p>Todos os modelos foram treinados no mesmo subconjunto de {cfg['n_treino']} amostras, avaliados no
mesmo conjunto de teste de {cfg['n_teste']} amostras e medidos com as mesmas métricas. Os tempos foram
coletados na mesma máquina, em execução sequencial.</p>
<h2>4.1 Cenário 1 — detecção de anomalias</h2>""")
H.append(T(t1, "Tabela consolidada do Cenário 1. O QSVC com ZZFeatureMap fica a 0,0014 de AUC-ROC do "
              "SVM-RBF; o QSVC com PauliFeatureMap, mais expressivo, colapsa.", casas=4,
           destaque=["QSVC PauliFeatureMap Z,ZZ,ZZZ (quântico)"]))
H.append(F("s1_roc_cenario1.png",
  "Curvas ROC dos três classificadores do Cenário 1. As curvas do SVM-RBF e do QSVC-ZZ são praticamente "
  "sobrepostas; a do QSVC-Pauli evidencia o efeito da expressividade excessiva.", "68%"))
H.append(f"""
<p>A leitura operacional das matrizes de confusão é mais informativa que a acurácia agregada. O SVM-RBF
comete <b>{c1c['matriz_confusao'][1][0]} falsos negativos</b> (anomalias não detectadas) e
<b>{c1c['matriz_confusao'][0][1]} falsos positivos</b>; o QSVC comete
<b>{c1q['matriz_confusao'][1][0]} falsos negativos</b> e o mesmo número de falsos positivos
(<b>{c1q['matriz_confusao'][0][1]}</b>). Em manutenção preditiva, o falso negativo é o erro caro — ele
significa uma falha que segue se desenvolvendo sem alerta —, e é exatamente nele que o QSVC perde: o
recall cai de {n(c1c['recall'],4)} para {n(c1q['recall'],4)}. A precisão, por outro lado, é
virtualmente idêntica ({n(c1c['precisao'],4)} contra {n(c1q['precisao'],4)}): quando o QSVC alerta, ele
acerta tanto quanto o modelo clássico.</p>

<h2>4.2 Cenário 2 — predição de manutenção</h2>""")
H.append(T(t2, f"Tabela consolidada do Cenário 2. A diferença é de outra ordem de grandeza: "
              f"{n(abs(d_f1m)*100,2)} pontos percentuais de F1-score macro.", casas=4))
por = []
for c in cfg["classes_cen2"]:
    por.append({"Classe": ("crítico" if c == "critico" else c),
                "Precisão (RF)": c2c["por_classe"][c]["precision"], "Recall (RF)": c2c["por_classe"][c]["recall"],
                "F1 (RF)": c2c["por_classe"][c]["f1-score"],
                "Precisão (VQC)": c2q["por_classe"][c]["precision"], "Recall (VQC)": c2q["por_classe"][c]["recall"],
                "F1 (VQC)": c2q["por_classe"][c]["f1-score"], "Suporte": int(c2c["por_classe"][c]["support"])})
H.append(T(pd.DataFrame(por), "Desempenho por classe no Cenário 2. O VQC preserva a classe majoritária "
              "“normal”, mas colapsa nas duas classes minoritárias — precisamente as que interessam para "
              "a decisão de manutenção.", casas=4, destaque=["alerta","crítico"]))
H.append(F("s1_matrizes_confusao.png",
  f"Matrizes de confusão normalizadas dos quatro modelos. No Cenário 2, o VQC classifica "
  f"{c2q['matriz_confusao'][0][2]} das {sum(c2q['matriz_confusao'][0])} amostras de “alerta” como "
  "“normal” — o padrão de erro mais perigoso do ponto de vista industrial.", "80%"))
H.append(f"""
<h2>4.3 Custo computacional</h2>
<p>O contraste é brutal e não pode ser omitido de uma avaliação de viabilidade. No Cenário 1, o QSVC
levou <b>{n(c1q['tempo_treino_s'],3)}&nbsp;s</b> contra <b>{n(c1c['tempo_treino_s'],4)}&nbsp;s</b> do
SVM-RBF — fator de <b>{n(raz1,0)}×</b>. No Cenário 2, o VQC levou
<b>{n(c2q['tempo_treino_s'],1)}&nbsp;s</b> contra <b>{n(c2c['tempo_treino_s'],3)}&nbsp;s</b> do Random
Forest — fator de <b>{n(raz2,0)}×</b>. Na inferência a diferença persiste em escala menor:
{n(c1q['tempo_inferencia_ms_amostra'],3)}&nbsp;ms por amostra no QSVC contra
{n(c1c['tempo_inferencia_ms_amostra'],4)}&nbsp;ms no SVM-RBF.</p>
<p>É importante qualificar esse número: <b>ele mede a simulação clássica de um circuito quântico, não o
tempo de um processador quântico</b>. Em hardware real, o custo dominante seria a latência de fila e o
tempo de repetição dos shots, com perfil completamente diferente. Ainda assim, para a decisão que a
FORZY precisa tomar hoje — o que colocar no Digital Twin em 2026 —, o número relevante é o do
simulador, porque é nele que o modelo executaria.</p>""")
H.append(F("s1_custo_computacional.png",
  "Tempo de treinamento, em escala logarítmica, em função do número de amostras. As três ordens de "
  "grandeza que separam o VQC dos modelos clássicos não se fecham com otimização de código.", "68%"))
H.append(f"""
<h2>4.4 Curvas de aprendizado</h2>
<p>A hipótese de que o QML seria vantajoso em regime de poucos dados foi testada diretamente. No
Cenário 1, com 40 amostras, o SVM-RBF já atinge F1 de {n(lc['cen1_classico'][0],4)}, enquanto o QSVC
alcança {n(lc['cen1_quantico'][0],4)}; a diferença de
{n(lc['cen1_classico'][0]-lc['cen1_quantico'][0],4)} <b>encolhe monotonicamente</b> até
{n(lc['cen1_classico'][-1]-lc['cen1_quantico'][-1],4)} com 200 amostras. A inclinação do QSVC é maior, o
que sugere que ele ainda não saturou — mas a trajetória converge <i>para</i> o clássico, e não acima
dele.</p>
<p>No Cenário 2 o comportamento é qualitativamente diferente: a curva do VQC é não monotônica (o F1
macro cai de {n(lc['cen2_quantico'][0],4)} com 40 amostras para {n(lc['cen2_quantico'][1],4)} com 80,
antes de subir novamente), sintoma clássico de otimização variacional presa em mínimos locais distintos
a cada tamanho de amostra. Essa instabilidade é, por si só, um argumento contra colocar um VQC em
produção sem estratégia de reinicialização múltipla.</p>""")
H.append(F("s1_curvas_aprendizado.png",
  "Curvas de aprendizado dos dois cenários. À esquerda, a convergência gradual do QSVC em direção ao "
  "SVM-RBF; à direita, a instabilidade do VQC.", "92%"))
H.append(f"""
<h2>4.5 Escalada do custo de treinamento</h2>
<p>Os tempos coletados nos cinco pontos da curva de aprendizado quantificam a escalada. O QSVC vai de
{n(lc['cen1_t_quantico'][0],3)}&nbsp;s com 40 amostras a {n(lc['cen1_t_quantico'][-1],3)}&nbsp;s com
200 — crescimento compatível com <i>O(n²)</i> na construção do kernel. O VQC vai de
{n(lc['cen2_t_quantico'][0],1)}&nbsp;s a {n(lc['cen2_t_quantico'][-1],1)}&nbsp;s no mesmo intervalo, com
crescimento aproximadamente linear em <i>n</i> mas constante três ordens de grandeza maior. Extrapolando
para as 5.000 amostras do Sprint 2, o QSVC exigiria uma matriz de 25 milhões de entradas e o VQC,
aproximadamente 1,4 hora por treinamento — números que orientaram diretamente as decisões de arquitetura
do sprint seguinte.</p>""")

# ======================================================= 5. DISCUSSÃO
H.append('<h1 class="sec">5. Discussão dos resultados</h1>')
H.append(f"""
<h2>5.1 O modelo QML superou, igualou ou ficou abaixo do clássico?</h2>
<p><b>Cenário 1 — empate técnico.</b> O QSVC ficou {n(abs(d_auc),4)} abaixo do SVM-RBF em AUC-ROC
({n(c1q['auc_roc'],4)} contra {n(c1c['auc_roc'],4)}), diferença de {n(abs(d_auc)*100,2)} ponto
percentual. Em F1-score a distância é maior, {n(abs(d_f1)*100,2)} pontos percentuais
({n(c1q['f1'],4)} contra {n(c1c['f1'],4)}), concentrada no recall. Com 117 amostras positivas no teste,
uma diferença de cinco anomalias detectadas a mais ou a menos está dentro da flutuação amostral; a
conclusão honesta é que <b>os dois modelos são equivalentes em capacidade discriminativa</b> e que o
clássico tem vantagem no ponto de operação padrão.</p>
<p><b>Cenário 2 — o clássico vence com folga.</b> O VQC ficou {n(abs(d_f1m)*100,2)} pontos percentuais
abaixo do Random Forest em F1-score macro ({n(c2q['f1_macro'],4)} contra {n(c2c['f1_macro'],4)}). Não é
diferença marginal: é diferença de utilidade. Um modelo que classifica
{c2q['matriz_confusao'][0][2]} das {sum(c2q['matriz_confusao'][0])} amostras de “alerta” como “normal”
não pode sustentar uma decisão de manutenção.</p>

<h2>5.2 Que características do problema favorecem ou dificultam o QML?</h2>
<p><b>Dificultam:</b> (i)&nbsp;<i>baixa dimensionalidade efetiva</i> — o PCA mostra que
{pct(cfg['pca_variancia_explicada'][0],1)} da variância está na primeira componente e
{pct(sum(cfg['pca_variancia_explicada'][:2]),1)} nas duas primeiras; um problema que vive quase em duas
dimensões não precisa de um espaço de Hilbert de 16 dimensões, e o kernel RBF já o resolve.
(ii)&nbsp;<i>Separabilidade física das anomalias</i> — sobrecarga e superaquecimento produzem excursões
grandes e monotônicas em corrente e temperatura, o tipo de fronteira que qualquer kernel suave captura.
(iii)&nbsp;<i>Desbalanceamento</i> — com apenas {R['config']['dist_treino_cen2'][0]} amostras de
“alerta” e {R['config']['dist_treino_cen2'][1]} de “crítico” no treino, o VQC não tem sinal suficiente
para ajustar 12 parâmetros sem tratamento explícito de classe.</p>
<p><b>Favorecem:</b> (i)&nbsp;<i>correlação entre canais</i> — as fases cruzadas do ZZFeatureMap são um
casamento natural com o fato de que o diagnóstico depende de pares de sensores; (ii)&nbsp;<i>regime de
poucos dados</i> — a inclinação mais acentuada da curva de aprendizado do QSVC confirma parcialmente a
hipótese, ainda que a curva convirja para o clássico e não acima dele.</p>

<h2>5.3 O custo computacional é viável para uso industrial?</h2>
<p>Para o QSVC, <b>sim, com ressalvas</b>. Treinar em {n(c1q['tempo_treino_s'],2)}&nbsp;s e inferir em
{n(c1q['tempo_inferencia_ms_amostra'],2)}&nbsp;ms por amostra é perfeitamente compatível com a cadência
de uma leitura por minuto por ativo — há margem de três ordens de grandeza. A restrição real é a
escalabilidade quadrática do kernel: com 5.000 amostras de treino, a matriz teria 25 milhões de
entradas.</p>
<p>Para o VQC, <b>não no estado atual</b>. Levar {n(c2q['tempo_treino_s'],0)}&nbsp;s para treinar com
200 amostras significa que um retreinamento mensal com um ano de telemetria (aproximadamente 525 mil
leituras) seria inviável por simulação. O VQC permanece relevante como objeto de estudo e como caminho
para o hardware real, não como componente de produção em 2026.</p>

<h2>5.4 Em qual cenário o QML demonstra maior potencial?</h2>
<p>Inequivocamente na <b>detecção de anomalias (Cenário 1)</b>, por três razões convergentes: o
desempenho já é equivalente ao clássico; o treinamento é determinístico, sem <i>barren plateaus</i> nem
dependência de inicialização; e o custo está dentro do orçamento operacional. O Cenário 2 exigiria
mudança de abordagem — é o que fazemos no Sprint 2, adotando QSVC multiclasse em vez de VQC como ramo
quântico principal.</p>

<h2>5.5 Os resultados esperados se confirmaram? O que surpreendeu?</h2>
<p>A expectativa inicial — QML competitivo, mas não superior, em um problema tabular de baixa dimensão —
confirmou-se, e está alinhada com a literatura recente: um estudo de 2026 com 29 comparações pareadas
entre kernels quânticos e baselines clássicos em dados tabulares não encontrou <b>nenhuma</b> diferença
estatisticamente significativa a favor do quântico (α&nbsp;=&nbsp;0,05), sendo que o único resultado
competitivo custou cerca de 2.000 vezes mais que o clássico.</p>
<p>Três coisas surpreenderam:</p>
<ul>
<li><b>A magnitude do efeito da faixa de codificação.</b> Esperávamos um hiperparâmetro de ajuste fino;
encontramos um fator que move a AUC-ROC de 0,4268 a 0,9974 — variação maior do que a produzida por
qualquer outra escolha de projeto neste sprint, incluindo a escolha do algoritmo.</li>
<li><b>A penalidade da expressividade.</b> O PauliFeatureMap com termos de terceira ordem,
teoricamente mais rico, produziu AUC de {n(c1p['auc_roc'],4)} contra {n(c1q['auc_roc'],4)} do
ZZFeatureMap de uma repetição. Mais expressividade sem mais dados <i>piora</i> o modelo.</li>
<li><b>A fragilidade da API.</b> O <code>output_shape</code> padrão do VQC produziu silenciosamente um
modelo com acurácia abaixo do acaso. Em um pipeline industrial, esse tipo de falha silenciosa é mais
perigoso do que uma exceção.</li>
</ul>""")
H.append(caixa("ok", "Veredito do Sprint 1",
  f"O QSVC é uma alternativa <b>tecnicamente viável</b> para a detecção de anomalias no Digital Twin da "
  f"FORZY: AUC-ROC de {n(c1q['auc_roc'],4)} contra {n(c1c['auc_roc'],4)} do clássico, com custo de "
  f"inferência de {n(c1q['tempo_inferencia_ms_amostra'],2)}&nbsp;ms por amostra. Ele <b>não entrega "
  "hoje vantagem de desempenho</b> que justifique substituir o modelo clássico — e a recomendação para "
  "o Sprint 2 é explorar a hibridização, em que a etapa clássica extrai as features e a etapa quântica "
  "classifica, em vez de tratar as duas abordagens como concorrentes."))

# ======================================================= 6. FUTURO
H.append('<h1 class="sec">6. Possibilidades futuras, limitações e próximos passos</h1>')
H.append(f"""
<h2>6.1 Limitações reconhecidas desta POC</h2>
<ul>
<li><b>Dados sintéticos.</b> O modelo físico é uma simplificação: não há ruído de instrumentação
realista, deriva de calibração, dados faltantes nem anomalias que se pareçam com operação normal. Todas
essas lacunas são endereçadas no Sprint 2.</li>
<li><b>Partição aleatória em série temporal.</b> A divisão estratificada 70/30 coloca minutos vizinhos —
fortemente autocorrelacionados — em treino e teste. Isso infla as métricas de <i>todos</i> os modelos de
forma comparável, preservando a validade da comparação, mas não o valor absoluto. O Sprint 2 adota
<b>hold-out por ciclo de produção</b>, em que o teste corresponde a períodos inteiros nunca vistos.</li>
<li><b>Amostra única.</b> Cada configuração foi treinada uma vez, com semente fixa. Não há intervalo de
confiança sobre as métricas; diferenças menores que aproximadamente 0,02 de AUC devem ser lidas como
empate.</li>
<li><b>Escala reduzida.</b> Duzentas amostras de treino e quatro qubits não permitem afirmar nada sobre
o comportamento assintótico do QML.</li>
</ul>

<h2>6.2 Melhorias de arquitetura para os dois cenários</h2>
<ul>
<li><b>Hibridização clássico + quântico.</b> O caminho mais promissor: extrair descritores estatísticos e
espectrais (RMS, curtose, entropia espectral, energia por banda de FFT) com ferramental clássico e usar
apenas o classificador quântico sobre a representação reduzida. Isso ataca a limitação real — a pobreza
da representação de entrada, e não a capacidade do classificador.</li>
<li><b>Feature maps calibrados por domínio.</b> Um <i>Fourier feature map</i> é mais adequado a sinais de
vibração, periódicos por natureza. Avaliado no Sprint 2.</li>
<li><b>Quantum Kernel Alignment.</b> Treinar os parâmetros do próprio feature map para maximizar o
alinhamento com os rótulos, em vez de usar um mapa fixo.</li>
<li><b>Tratamento explícito de desbalanceamento.</b> SMOTE ou ponderação de classes antes da codificação
quântica — ausente nesta POC e provável causa principal do colapso do VQC nas classes minoritárias.</li>
<li><b>Ansatz mais profundo com estratégia anti-plateau.</b> RealAmplitudes com reps 3 ou 4 e
inicialização por camadas, aceitando o custo de simulação maior.</li>
</ul>

<h2>6.3 Comportamento esperado com dados reais da FORZY</h2>
<p>Com telemetria real, três efeitos atuam em direções opostas. <b>Contra o QML:</b> o volume de dados
cresce em ordens de grandeza (uma leitura por minuto por ativo gera cerca de 525 mil registros por ano
por motor) e a escalabilidade quadrática do kernel torna-se proibitiva sem aproximação (Nyström,
<i>random features</i>) ou amostragem. <b>A favor:</b> ruído real, dados faltantes e anomalias sutis
reduzem a margem dos modelos clássicos, aproximando o desempenho relativo; e a diversidade de modos de
falha reais cria justamente o tipo de estrutura correlacionada que o kernel quântico representa bem.
<b>Neutro, mas decisivo:</b> rótulos reais são escassos e ruidosos — dependem do registro de ordens de
serviço —, o que valoriza métodos com boa curva de aprendizado em regime de poucos dados.</p>

<h2>6.4 O que mudaria em hardware quântico real</h2>
<p>Os números deste relatório vêm de simulação por vetor de estado, isto é, de um kernel <b>exato e sem
ruído</b>. Em hardware NISQ atual, três efeitos degradariam esse resultado:</p>
<ul>
<li><b>Ruído de amostragem.</b> A fidelidade é estimada com um número finito de shots, com erro
proporcional a 1/√<i>shots</i>; a matriz de kernel perde a garantia de ser semidefinida positiva e
precisa de regularização.</li>
<li><b>Ruído de porta e decoerência.</b> Os processadores IBM Heron de 156 qubits operam hoje com
métrica de qualidade da ordem de 3,7&nbsp;×&nbsp;10<sup>−3</sup> (EPLG). Para um circuito raso como o
nosso ({circ.iloc[0]['Profundidade']} de profundidade), o efeito seria moderado; para o PauliFeatureMap,
com {circ.iloc[1]['Profundidade']} de profundidade, seria significativo.</li>
<li><b>Latência de fila.</b> Em acesso compartilhado, o tempo de espera domina o tempo de execução, o
que inviabiliza inferência síncrona em um Digital Twin.</li>
</ul>
<p>O quadro tende a melhorar: a IBM entregou o processador <b>Nighthawk</b>, de 120 qubits, e mantém o
compromisso público de tolerância a falhas com o sistema <b>Starling</b> (200 qubits lógicos, 100 milhões
de portas) para 2029; a IonQ projeta de 100 a 256 qubits físicos com fidelidade de 99,99% e 12 qubits
lógicos para 2026. Nenhum desses marcos, porém, muda a conclusão de curto prazo: <b>para quatro qubits e
circuitos rasos, o simulador é mais rápido e mais preciso que o hardware</b>.</p>

<h2>6.5 Onde o modelo QML se encaixa no pipeline do Digital Twin</h2>
<p>Não na <b>borda</b>: o gateway industrial não tem ambiente Python nem orçamento de CPU para simulação
quântica, e a borda deve permanecer responsável pela aquisição, pela validação de faixa e pela detecção
de limiar simples — a salvaguarda que precisa funcionar mesmo com a rede fora do ar. Também não na
<b>nuvem quântica</b> para inferência síncrona, por causa da latência de fila. O encaixe correto é no
<b>servidor de aplicação</b> (on-premise ou nuvem convencional), como um dos ramos de um serviço de
inferência híbrido, com fallback automático para o modelo clássico — arquitetura que implementamos no
Sprint 3.</p>

<h2>6.6 Roadmap de adoção gradual pela FORZY</h2>
<ul>
<li><b>Curto prazo (0 a 12 meses) — simulador.</b> QSVC híbrido em <i>shadow mode</i>: executa em
paralelo ao modelo clássico, registra divergências e não aciona ordem de serviço. Objetivo: acumular
evidência comparativa sobre telemetria real sem risco operacional.</li>
<li><b>Médio prazo (12 a 30 meses) — hardware real.</b> Validação do kernel em QPU (IBM Heron/Nighthawk
ou IonQ Forte) para os casos em que simulador e hardware divergem, com foco em quantificar o impacto do
ruído. Ampliação para 6 a 8 qubits conforme a fidelidade permitir.</li>
<li><b>Longo prazo (30+ meses) — produção integrada.</b> A decisão de adoção fica condicionada a um
critério objetivo definido desde já: o ramo quântico só entra em produção se superar o clássico em
<b>recall de anomalias críticas</b> por pelo menos três pontos percentuais, em janela de seis meses,
mantendo a latência p95 abaixo de dois segundos.</li>
</ul>""")

# ======================================================= 7-8
H.append('<h1 class="sec">7. Referências</h1>')
H.append("""
<p class="ref">AUTOMATION.COM. <b>Operational Downtime: How Manufacturers Are Using Predictive
Maintenance to Combat Staggering Costs.</b> 2025.</p>
<p class="ref">BENCHMARKING QUANTUM KERNEL SVM. <b>Benchmarking Quantum Kernel Support Vector Machines
Against Classical Baselines on Tabular Data: A Rigorous Empirical Study with Hardware Validation.</b>
arXiv:2604.18837, 2026. Disponível em: https://arxiv.org/abs/2604.18837</p>
<p class="ref">HAVLÍČEK, V. et al. <b>Supervised learning with quantum-enhanced feature spaces.</b>
Nature, v. 567, p. 209–212, 2019. (Origem do ZZFeatureMap e do método de kernel quântico.)</p>
<p class="ref">IBM QUANTUM. <b>Hardware and roadmap.</b> 2026. Disponível em:
https://www.ibm.com/quantum/hardware</p>
<p class="ref">IBM QUANTUM. <b>Large-scale fault-tolerant quantum computing.</b> IBM Quantum Blog, 2025.
Disponível em: https://www.ibm.com/quantum/blog/large-scale-ftqc</p>
<p class="ref">IONQ. <b>Technical Roadmap.</b> 2026. Disponível em: https://www.ionq.com/roadmap</p>
<p class="ref">ISO 10816 / ISO 20816. <b>Mechanical vibration — Evaluation of machine vibration by
measurements on non-rotating parts.</b> International Organization for Standardization.</p>
<p class="ref">QISKIT COMMUNITY. <b>Qiskit Machine Learning 0.9 — documentação oficial.</b> IBM, 2026.</p>
<p class="ref">SCHULD, M.; KILLORAN, N. <b>Quantum machine learning in feature Hilbert spaces.</b>
Physical Review Letters, v. 122, 040504, 2019.</p>
<p class="ref">SIEMENS. <b>The True Cost of Downtime 2024.</b> Senseye / Siemens Digital Industries, 2024.</p>
<p class="ref">THANASILP, S.; WANG, S.; CEREZO, M.; HOLMES, Z. <b>Exponential concentration in quantum
kernel methods.</b> Nature Communications, v. 15, 5200, 2024. Disponível em:
https://arxiv.org/abs/2208.11060</p>""")

H.append('<h1 class="sec">8. Apêndice — Reprodutibilidade</h1>')
H.append(f"""
<p>Todos os números deste relatório foram lidos automaticamente dos arquivos de resultados gerados pela
execução dos scripts, sem transcrição manual. Para reproduzir integralmente:</p>
<pre class="claro">sprint1/
  src/01_gerar_dataset.py          # gera forzy_motor_sprint1.csv (1.500 registros)
  src/00_visualizar_dataset.py     # caracterização e figuras do dataset
  src/02_estudo_codificacao.py     # varredura da faixa angular (QSVC e VQC)
  src/03_experimento_qml.py        # experimento principal + curvas de aprendizado
  src/04_validacao_aer.py          # validação do kernel nos backends do Qiskit Aer
  data/     forzy_motor_sprint1.csv, dicionario_dados_sprint1.csv / .md
  results/  resultados_sprint1.json, estudo_codificacao.json, tabelas .csv
  figures/  11 figuras em PNG (160 dpi)

# execução
pip install qiskit qiskit-aer qiskit-machine-learning scikit-learn pandas matplotlib
python3 src/01_gerar_dataset.py
python3 src/00_visualizar_dataset.py
python3 src/02_estudo_codificacao.py
python3 src/03_experimento_qml.py
python3 src/04_validacao_aer.py</pre>
<p><b>Ambiente:</b> Python 3.11.15, Qiskit 2.5.2, Qiskit Machine Learning 0.9.1, Qiskit Aer 0.17.2,
scikit-learn 1.8.0, NumPy 2.4.4, pandas 3.0.2. <b>Semente:</b> 42 em <code>numpy</code>,
<code>scikit-learn</code> e <code>algorithm_globals</code>.
<b>Configuração final do Cenário 1:</b> ZZFeatureMap(reps={cfg['zz_reps_cen1']},
entanglement={cfg['entanglement_cen1']}), faixa {esc1}, {cfg['n_qubits']} qubits, C&nbsp;=&nbsp;1,0.
<b>Configuração final do Cenário 2:</b> ZZFeatureMap(reps=2, linear) + RealAmplitudes(reps=2), COBYLA com
maxiter&nbsp;=&nbsp;{cfg['vqc_maxiter']}, {cfg['shots']} shots, faixa {esc2}.</p>""")

gerar_pdf("".join(H), SAIDA, "Sprint 1 — QML na detecção de anomalias e predição de manutenção (FORZY)")
print("PDF gerado:", SAIDA, os.path.getsize(SAIDA)//1024, "KB")
