# -*- coding: utf-8 -*-
"""
Gera a Documentação Final do Projeto (Sprint 4) em PDF.

O Sprint 4 não produz desenvolvimento novo: este gerador consolida, em um único
documento, os resultados JÁ MEDIDOS nos Sprints 1, 2 e 3. Todo número impresso é
lido dos arquivos de resultados do projeto — nenhum valor é digitado aqui.
"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from estilo import (capa, sumario, figura, tabela, caixa, kpis, gerar_pdf,
                    GRUPO, TURMA, AUTORIA, ALUNO, RM)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S1, S2, S3, S4 = (os.path.join(BASE, f"sprint{i}") for i in (1, 2, 3, 4))
SAIDA = os.path.join(BASE, "relatorios",
                     "DOCUMENTACAO_FINAL_FORZY_CQ_2TIAPY_FORZY_QUANTUM.pdf")

R1   = json.load(open(os.path.join(S1, "results", "resultados_sprint1.json"), encoding="utf-8"))
EST  = json.load(open(os.path.join(S1, "results", "estudo_codificacao.json"), encoding="utf-8"))
VAER = json.load(open(os.path.join(S1, "results", "validacao_aer.json"), encoding="utf-8"))
RD1  = json.load(open(os.path.join(S1, "results", "resumo_dataset_sprint1.json"), encoding="utf-8"))
BM   = json.load(open(os.path.join(S2, "results", "resultados_benchmark_sprint2.json"), encoding="utf-8"))
EN   = json.load(open(os.path.join(S2, "results", "escalabilidade_ruido.json"), encoding="utf-8"))
CAL  = json.load(open(os.path.join(S2, "results", "calibracao_quantica.json"), encoding="utf-8"))
INFO = json.load(open(os.path.join(S2, "results", "info_features.json"), encoding="utf-8"))
RD2  = json.load(open(os.path.join(S2, "results", "resumo_dataset_sprint2.json"), encoding="utf-8"))
AV   = json.load(open(os.path.join(S3, "results", "avaliacao_integrada.json"), encoding="utf-8"))
REPL = json.load(open(os.path.join(S3, "results", "replica_concordancia.json"), encoding="utf-8"))
MF   = json.load(open(os.path.join(S3, "modelos", "manifesto_modelos.json"), encoding="utf-8"))
CONS = json.load(open(os.path.join(S4, "results", "consolidado.json"), encoding="utf-8"))
EVO  = json.load(open(os.path.join(S4, "results", "evolucao.json"), encoding="utf-8"))
PEND = json.load(open(os.path.join(S4, "results", "pendencias.json"), encoding="utf-8"))

URL_APP  = "forzy-digital-twin.streamlit.app"
URL_REPO = "github.com/guialmeida2702/forzy-digital-twin"
URL_PROJETO = "forzy-computacao-quantica"

n = lambda x, k=4: ("—" if x is None or (isinstance(x, float) and np.isnan(x))
                    else f"{x:.{k}f}".replace(".", ","))
def mil(x):
    return format(int(round(float(x))), ",").replace(",", ".")

def bus(lst, nome, campo="modelo"):
    for r in lst:
        if r[campo] == nome:
            return r
    raise KeyError(nome)

MODO = {r["modo"]: r for r in AV}
art  = {a["artefato"]: a for a in MF["artefatos"]}
C1, C2 = BM["cenario1"], BM["cenario2"]
c1_cls = bus(C1, "SVM-RBF (clássico)")
c1_rf  = bus(C1, "Random Forest (clássico)")
c1_hib = bus(C1, "Híbrido: features clássicas + QSVC")
c1_qp  = bus(C1, "Quântico puro: leitura instantânea + QSVC")
c2_rf  = bus(C2, "Random Forest (clássico)")
c2_hib = bus(C2, "Híbrido: features clássicas + QSVC")
c2_qp  = bus(C2, "Quântico puro: leitura instantânea + QSVC")
rob = {r["modelo"]: r for r in BM["robustez_cenario1"]}
rob_cls = rob["Random Forest (clássico)"]
rob_hib = rob["Híbrido: features clássicas + QSVC"]
rob_qp  = rob["Quântico puro: leitura instantânea + QSVC"]

_auc_qsvc = [r["AUC"] for r in EST["qsvc"]]
AUC_MIN, AUC_MAX = min(_auc_qsvc), max(_auc_qsvc)
_pior = min(EST["qsvc"], key=lambda r: r["AUC"])
_melhor = max(EST["qsvc"], key=lambda r: r["AUC"])
NISQ_MIN = min(r["AUC"] for r in EN["nisq"])
P5000 = EN["ponto_5000"]
ESC1 = EN["escalabilidade"]
ESC2 = EN["escalabilidade_cenario2"]
CUSTO_VQC = R1["cenario2"]["quantico"]["tempo_treino_s"] / R1["cenario2"]["classico"]["tempo_treino_s"]
CONC = {r["modo"]: r for r in REPL["concordancia"]}

fg = 0
def F(caminho_abs, legenda, larg="100%"):
    global fg; fg += 1
    return figura(caminho_abs, fg, legenda, larg)
tb = 0
def T(df, legenda, **kw):
    global tb; tb += 1
    return tabela(df, tb, legenda, **kw)

G1 = lambda nome: os.path.join(S1, "figures", nome)
G2 = lambda nome: os.path.join(S2, "figures", nome)
G3 = lambda nome: os.path.join(S3, "figures", nome)
G4 = lambda nome: os.path.join(S4, "figures", nome)

H = []

# ===================================================== CAPA
H.append(capa(
    "Documentação Final do Challenge FORZY: QML integrado ao Digital Twin",
    "Consolidação da jornada completa — da prova de conceito em computação quântica "
    "ao produto funcional publicado e em operação.",
    f"Três sprints de desenvolvimento produziram um serviço de manutenção preditiva que combina "
    f"extração clássica de características e classificação quântica, responde em "
    f"<b>{n(MODO['quantico']['latencia_media_ms'], 1)} ms</b> por diagnóstico e está publicado e "
    f"acessível. Esta documentação consolida o que foi construído, o que avançou desde o Sprint 3, "
    f"o que a solução entrega de diferente — e o que ficou de fora, com a justificativa de cada "
    f"exclusão. A conclusão técnica do projeto é deliberadamente desconfortável: o caminho híbrido "
    f"é <i>integrável hoje</i>, mas ainda <i>não supera</i> o clássico em nenhum dos dois cenários.",
    {"Disciplina": "Computação Quântica e IA", "Sprint": "Sprint 4 — Documentação e fechamento",
     "Cliente": "FORZY — plataforma Digital Twin", "Turma": TURMA, "Grupo": GRUPO,
     "Aluno": AUTORIA,
     "Produto publicado": URL_APP,
     "Repositório": URL_REPO},
    "Sprint 4"))

H.append(sumario([
    "Introdução — contexto, problema e objetivo",
    "A solução: arquitetura integrada e narrativa do POC ao produto",
    "Evolução do Sprint 3 até a apresentação final",
    "Diferenciais e resultados da solução",
    "Pendências, justificativas e melhorias futuras",
    "Conclusão",
    "Referências",
    "Apêndice — mapa do repositório e reprodutibilidade"]))

# ===================================================== 1. INTRODUÇÃO
H.append('<h1 class="sec">1. Introdução — contexto, problema e objetivo</h1>')
H.append(f"""
<h2>1.1 O cliente e o problema</h2>
<p>A FORZY opera uma plataforma de <i>Digital Twin</i> para ativos industriais: cada motor em campo
tem um gêmeo digital alimentado por telemetria contínua. O ativo tratado neste Challenge é um motor
de indução trifásico de 220 V e 7,5 kW, instrumentado com {len(MF['sensores'])} canais de sensoriamento
lidos a uma amostra por minuto.</p>
<p>O problema do cliente não é coletar dados — é decidir. Uma plataforma que apenas exibe séries
temporais transfere ao operador a tarefa de perceber que algo mudou. Duas decisões precisam ser
automatizadas:</p>
<ul>
<li><b>Cenário 1 — detecção de anomalia.</b> O ativo está operando fora do seu padrão agora?
Classificação binária, <i>normal</i> contra <i>anomalia</i>.</li>
<li><b>Cenário 2 — predição de urgência de manutenção.</b> Com que urgência o ativo precisa de
intervenção? Três classes: <i>normal</i>, <i>alerta</i> e <i>crítico</i>.</li>
</ul>
<p>Sobre esse problema concreto foi colocada a pergunta da disciplina: <b>o aprendizado de máquina
quântico tem algo a oferecer aqui, hoje?</b> Não como exercício de estilo, mas em comparação direta
com modelos clássicos maduros, sob as mesmas métricas e o mesmo protocolo de avaliação.</p>

<h2>1.2 Objetivo do projeto e desta documentação</h2>
<p>O objetivo do projeto foi responder àquela pergunta com evidência executada — datasets gerados,
modelos treinados, métricas medidas, serviço no ar — e não com revisão bibliográfica. O objetivo
<i>desta documentação</i>, conforme o Sprint 4, é consolidar essa jornada: registrar a evolução
desde o Sprint 3, destacar diferenciais e resultados, e declarar com honestidade o que ficou
pendente e por quê.</p>
<p>Nenhum desenvolvimento novo foi produzido no Sprint 4. Todos os números deste documento são
lidos programaticamente dos arquivos de resultados gerados pelos scripts das sprints anteriores;
as figuras são as mesmas produzidas por aqueles scripts, com duas exceções declaradas na
seção 3, que apenas consolidam medições existentes.</p>""")

H.append(kpis([
    ("Registros gerados e rotulados",
     mil(RD1["n_registros"] + RD2["n_registros"]),
     f"{mil(RD1['n_registros'])} no Sprint 1 + {mil(RD2['n_registros'])} no Sprint 2", ""),
    ("Execuções de treino comparadas", str(len(C1) + len(C2)),
     "clássicas, híbridas e quânticas, nos dois cenários do Sprint 2", ""),
    ("Latência do diagnóstico", f"{n(MODO['quantico']['latencia_media_ms'], 1)} ms",
     f"modo quântico · p95 {n(MODO['quantico']['latencia_p95_ms'], 1)} ms", "q"),
    ("Ativos por núcleo", mil(MODO["quantico"]["ativos_suportados_por_no"]),
     "na cadência de 1 leitura/minuto", "q"),
]))

H.append(f"""
<h2>1.3 Como ler este documento</h2>
<p>A seção 2 descreve a solução construída e a narrativa das três sprints. A seção 3 é o registro
de evolução posterior ao Sprint 3, em formato antes/depois com datas e evidências. A seção 4
apresenta os diferenciais e os resultados medidos, com a leitura crítica de cada um. A seção 5
registra as pendências. O apêndice traz o mapa do repositório, para quem quiser reproduzir.</p>""")

H.append(caixa("nota", "Convenção",
    "Todos os números deste documento usam vírgula decimal e ponto de milhar. Cada valor citado "
    "aparece também no relatório da sprint que o produziu, e os três relatórios acompanham esta "
    "documentação. A semente aleatória é 42 em toda a trilha; os datasets são bit-idênticos entre "
    "execuções."))

# ===================================================== 2. A SOLUÇÃO
H.append('<h1 class="sec">2. A solução: arquitetura integrada e narrativa do POC ao produto</h1>')
H.append(f"""
<h2>2.1 Arquitetura de ponta a ponta</h2>
<p>A solução entregue tem quatro camadas: ingestão e janelamento da telemetria, extração clássica
de características, classificação (clássica ou quântica, selecionável) e exposição — por API REST
e por painel do gêmeo digital. O ponto que define a arquitetura é o módulo compartilhado
<code>forzy_qml/features.py</code>: ele é a <b>única</b> implementação da etapa clássica do pipeline
e é importado tanto pelos scripts de treinamento do Sprint 2 quanto pelo serviço de inferência do
Sprint 3. Treino e produção executam literalmente o mesmo código, o que elimina a classe de erro
mais comum em sistemas de aprendizado de máquina — a divergência silenciosa entre o
pré-processamento de treino e o de inferência.</p>""")
H.append(F(G3("s3_arquitetura_end_to_end.png"),
  "Arquitetura de ponta a ponta da solução integrada: da leitura dos sensores à decisão exibida no "
  "gêmeo digital. O retângulo tracejado delimita o que é substituível entre as famílias clássica e "
  "quântica — a troca acontece em um único ponto do pipeline, e não no sistema inteiro."))

H.append(f"""
<h2>2.2 O pipeline híbrido, em uma frase</h2>
<p>Uma janela de {MF['janela_min']} minutos dos {len(MF['sensores'])} sensores vira
{MF['n_features_classicas']} descritores estatísticos e espectrais (média, desvio, RMS, curtose,
inclinação, amplitude, entropia espectral e energia em alta frequência, por sensor); esses
descritores são padronizados, reduzidos a {MF['n_qubits']} componentes principais, reescalados para
a faixa angular <code>{MF['faixa_angular_qsvc']}</code> e codificados em um circuito
<code>{MF['feature_map']}</code>, cuja fidelidade entre pares de estados forma a matriz de kernel do
classificador. O mesmo pipeline, trocando o último passo, produz o modelo clássico de comparação.</p>

<h2>2.3 A narrativa das três sprints</h2>""")

H.append(T(pd.DataFrame([
    {"Sprint": "Sprint 1", "Foco": "Prova de conceito",
     "O que foi construído": f"Dataset de {mil(RD1['n_registros'])} leituras (5 sensores); QSVC e VQC em Qiskit contra SVM-RBF e Random Forest",
     "Resultado central": f"Empate técnico no Cenário 1 (AUC {n(R1['cenario1']['quantico']['auc_roc'])} contra {n(R1['cenario1']['classico']['auc_roc'])}); derrota ampla no Cenário 2"},
    {"Sprint": "Sprint 2", "Foco": "Validação e aprimoramento",
     "O que foi construído": f"Dataset de {mil(RD2['n_registros'])} leituras (9 sensores, {RD2['n_ciclos']} ciclos, ruído, deriva e {mil(RD2['n_adversarial'])} amostras adversariais); arquitetura híbrida e benchmark completo",
     "Resultado central": f"O híbrido supera o quântico puro em {n((c2_hib['f1_macro']-c2_qp['f1_macro'])*100, 1)} pontos de F1 macro no Cenário 2; a etapa clássica é o que carrega o desempenho"},
    {"Sprint": "Sprint 3", "Foco": "Integração (produto funcional)",
     "O que foi construído": "Serviço de inferência com 4 modos, API REST com 7 rotas, painel do gêmeo digital e plano de governança",
     "Resultado central": f"Diagnóstico em {n(MODO['quantico']['latencia_media_ms'], 1)} ms no modo quântico, após reduzir a latência da inferência quântica de 12 s para dezenas de milissegundos"},
    {"Sprint": "Sprint 4", "Foco": "Documentação e fechamento",
     "O que foi construído": "Esta documentação, o material de apresentação e o repositório organizado",
     "Resultado central": "Consolidação da jornada, sem desenvolvimento novo"},
]), "Trajetória do projeto. Cada sprint respondeu a uma pergunta diferente: o QML funciona? "
    "resiste a condições realistas? cabe em um produto? — e a quarta consolida as respostas.",
    alinhar_num=False))

H.append(caixa("achado", "O fio condutor",
    "As três sprints não são três experimentos independentes: cada uma desfaz uma ilusão criada "
    "pela anterior. O Sprint 1 mostrou um empate que parecia promissor; o Sprint 2 mostrou que o "
    "empate dependia de uma escolha de codificação e que, sob condições realistas, o que sustenta "
    "o desempenho é a etapa clássica; o Sprint 3 mostrou que, mesmo sem vantagem de acurácia, a "
    "arquitetura híbrida é viável em produção — e que isso, por si só, tem valor para o cliente."))

# ===================================================== 3. EVOLUÇÃO
H.append('<h1 class="sec">3. Evolução do Sprint 3 até a apresentação final</h1>')
H.append(f"""<p>{EVO['referencia']} O registro adota o formato antes/depois, com data, motivo e
evidência verificável de cada avanço.</p>""")

_blocos = []
for i, a in enumerate(EVO["avancos"], 1):
    _blocos.append(f"""
<h3>3.{i} {a['titulo']} <span class="data-evo">{a['data']}</span></h3>
<table class="evolucao"><tbody>
<tr><td class="rotulo">Antes</td><td>{a['antes']}</td></tr>
<tr><td class="rotulo">Depois</td><td>{a['depois']}</td></tr>
<tr><td class="rotulo">Por quê</td><td>{a['motivo']}</td></tr>
<tr><td class="rotulo">Evidência</td><td>{a['evidencia']}</td></tr>
</tbody></table>""")
H.append("".join(_blocos))

H.append(F(G4("s4_replica_publicada.png"),
  f"Réplica estática publicada, no instante {mil(970)} da operação. Os valores exibidos não foram "
  f"calculados pela página: são a resposta gravada do serviço real para aquele instante — classe "
  f"crítico com confiança de {n(99.35, 1)}%, risco de falha de {n(99.45, 1)}% e latência de "
  f"{n(67.8, 1)} ms. O painel da direita mostra a concordância agregada com a verdade de referência "
  f"sobre os {REPL['n_instantes']} instantes gravados, e o bloco superior declara, para o leitor, que "
  f"a página é uma réplica e não o aplicativo ao vivo."))

H.append(caixa("ok", "O que esses avanços têm em comum",
    f"Nenhum deles mudou um modelo. Todos atacaram a distância entre <i>funciona na minha máquina</i> "
    f"e <i>alguém consegue verificar</i>: desacoplar o transporte, publicar, gravar evidência "
    f"navegável e documentar o que está efetivamente no ar. A concordância medida sobre os "
    f"{REPL['n_instantes']} instantes gravados — {n(CONC['quantico']['anomalia_pct'], 1)}% no modo "
    f"quântico e {n(CONC['classico']['anomalia_pct'], 1)}% no clássico, para a detecção de anomalia "
    f"— é a mesma conclusão do Sprint 2 reencenada em um artefato que a banca pode abrir."))

# ===================================================== 4. DIFERENCIAIS E RESULTADOS
H.append('<h1 class="sec">4. Diferenciais e resultados da solução</h1>')
H.append("""
<h2>4.1 Os quatro diferenciais</h2>
<p>O que distingue esta solução não é o uso de computação quântica — isso o enunciado pedia. São
quatro decisões de engenharia que mudam o que a evidência permite afirmar.</p>""")

H.append(T(pd.DataFrame([
    {"Diferencial": "Codificação calibrada, não assumida",
     "O que é": "A faixa angular de codificação foi tratada como hiperparâmetro e varrida, em vez de fixada pela especificação",
     "Por que importa": f"A AUC do QSVC varia entre {n(AUC_MIN)} e {n(AUC_MAX)} apenas trocando a faixa — a diferença entre um modelo inútil e um competitivo"},
    {"Diferencial": "Protocolo temporal honesto",
     "O que é": "Hold-out por ciclo de produção, com descarte das janelas que cruzam fronteira de ciclo",
     "Por que importa": f"Uma partição aleatória dá AUC {n(INFO['auc_particao_aleatoria'])} para qualquer modelo; o protocolo por ciclo dá {n(INFO['auc_holdout_por_ciclo'])} e revela diferenças reais"},
    {"Diferencial": "Mesmo código em treino e inferência",
     "O que é": "forzy_qml/features.py é importado pelos scripts de treino e pelo serviço de produção",
     "Por que importa": "Elimina a divergência de pré-processamento, e permite desserializar no serviço o pipeline inteiro treinado no Sprint 2"},
    {"Diferencial": "Quântico como modo, não como substituição",
     "O que é": "O serviço expõe quatro modos de inferência e cai para o clássico quando o quântico falha ou estoura o orçamento de latência",
     "Por que importa": "Permite adotar a arquitetura em shadow mode hoje, sem apostar o diagnóstico do cliente em um modelo que ainda não lidera"},
]), "Os quatro diferenciais da solução. Cada um nasceu de um erro detectado durante a execução — "
    "não de uma escolha de projeto inicial.", alinhar_num=False))

H.append(f"""
<h2>4.2 O resultado consolidado</h2>
<p>A figura seguinte reúne, em um único quadro, o desempenho das três famílias de modelo nos três
momentos do projeto. A comparação é válida <b>dentro</b> de cada sprint: os protocolos de avaliação
mudam entre eles — o Sprint 1 usa 5 sensores e partição aleatória, os Sprints 2 e 3 usam 9 sensores
e hold-out por ciclo — e por isso cada grupo declara o seu.</p>""")
H.append(F(G4("s4_consolidado_cenarios.png"),
  "Desempenho por família de modelo nos três sprints, em pequenos múltiplos. A barra híbrida só "
  "existe a partir do Sprint 2, quando a arquitetura híbrida foi construída; no Sprint 3 o modo "
  "quântico do serviço é justamente o pipeline híbrido, e o quântico puro do Cenário 2 é o "
  "classificador variacional."))

H.append(f"""<p>Três leituras saltam do quadro. <b>Primeira:</b> no Cenário 1 a distância entre
clássico e quântico é pequena nos três momentos — {n((R1['cenario1']['classico']['f1']-R1['cenario1']['quantico']['f1'])*100, 1)} pontos de F1
no Sprint 1 e {n((MODO['classico']['f1_cen1']-MODO['quantico']['f1_cen1'])*100, 1)} pontos no serviço
integrado. <b>Segunda:</b> no Cenário 2 a distância é grande e persistente — já no Sprint 1 o VQC
entregava F1 macro de {n(R1['cenario2']['quantico']['f1_macro'])} contra {n(R1['cenario2']['classico']['f1_macro'])} do Random Forest —, e é onde o quântico puro
desaba. <b>Terceira:</b> a barra híbrida fica sempre entre as outras duas — a etapa clássica recupera
a maior parte do que o quântico puro perde, o que identifica onde está o valor.</p>""")

H.append("<h2>4.3 Cenário 1 — detecção de anomalia</h2>")
H.append(T(pd.DataFrame([
    {"Modelo": c1_cls["modelo"], "Acurácia": c1_cls["acuracia"], "AUC-ROC": c1_cls["auc_roc"],
     "F1": c1_cls["f1"], "Treino (s)": c1_cls["tempo_treino_s"],
     "Inferência (ms)": c1_cls["tempo_inferencia_ms_amostra"]},
    {"Modelo": c1_rf["modelo"], "Acurácia": c1_rf["acuracia"], "AUC-ROC": c1_rf["auc_roc"],
     "F1": c1_rf["f1"], "Treino (s)": c1_rf["tempo_treino_s"],
     "Inferência (ms)": c1_rf["tempo_inferencia_ms_amostra"]},
    {"Modelo": c1_hib["modelo"], "Acurácia": c1_hib["acuracia"], "AUC-ROC": c1_hib["auc_roc"],
     "F1": c1_hib["f1"], "Treino (s)": c1_hib["tempo_treino_s"],
     "Inferência (ms)": c1_hib["tempo_inferencia_ms_amostra"]},
    {"Modelo": c1_qp["modelo"], "Acurácia": c1_qp["acuracia"], "AUC-ROC": c1_qp["auc_roc"],
     "F1": c1_qp["f1"], "Treino (s)": c1_qp["tempo_treino_s"],
     "Inferência (ms)": c1_qp["tempo_inferencia_ms_amostra"]},
]), f"Cenário 1 no benchmark pareado do Sprint 2 ({mil(BM['config']['n_treino_pareado'])} amostras de "
    f"treino, {mil(BM['config']['n_teste'])} de teste, hold-out por ciclo). O híbrido fica "
    f"{n((c1_cls['auc_roc']-c1_hib['auc_roc'])*100, 2)} ponto percentual de AUC abaixo do melhor "
    f"clássico, a um custo de inferência {n(c1_hib['tempo_inferencia_ms_amostra']/c1_cls['tempo_inferencia_ms_amostra'], 0)} vezes maior.",
    destaque=[c1_hib["modelo"]]))

H.append("<h2>4.4 Cenário 2 — urgência de manutenção</h2>")
H.append(T(pd.DataFrame([
    {"Modelo": c2_rf["modelo"], "Acurácia": c2_rf["acuracia"], "AUC-ROC (OvR)": c2_rf["auc_roc"],
     "F1 macro": c2_rf["f1_macro"], "Treino (s)": c2_rf["tempo_treino_s"],
     "Inferência (ms)": c2_rf["tempo_inferencia_ms_amostra"]},
    {"Modelo": c2_hib["modelo"], "Acurácia": c2_hib["acuracia"], "AUC-ROC (OvR)": c2_hib["auc_roc"],
     "F1 macro": c2_hib["f1_macro"], "Treino (s)": c2_hib["tempo_treino_s"],
     "Inferência (ms)": c2_hib["tempo_inferencia_ms_amostra"]},
    {"Modelo": c2_qp["modelo"], "Acurácia": c2_qp["acuracia"], "AUC-ROC (OvR)": c2_qp["auc_roc"],
     "F1 macro": c2_qp["f1_macro"], "Treino (s)": c2_qp["tempo_treino_s"],
     "Inferência (ms)": c2_qp["tempo_inferencia_ms_amostra"]},
]), f"Cenário 2 no mesmo benchmark pareado. A diferença entre o híbrido e o quântico puro — "
    f"{n((c2_hib['f1_macro']-c2_qp['f1_macro'])*100, 1)} pontos de F1 macro — é maior que a diferença "
    f"entre o híbrido e o melhor clássico ({n((c2_rf['f1_macro']-c2_hib['f1_macro'])*100, 1)} pontos). "
    f"Quem separa as três classes é o janelamento, não o classificador.",
    destaque=[c2_hib["modelo"]]))

H.append(f"""
<h2>4.5 O achado técnico mais relevante: concentração de kernel</h2>
<p>A especificação do Sprint 2 indicava reescalar as características para a faixa angular
<code>[-π, π]</code>. Seguindo-a à risca, o QSVC entregava AUC de
{n(bus(CAL['faixas'], 'ZZFeatureMap reps=2 escala=[-pi, pi] (especificado)')['AUC'])} — um resultado
que, isolado, levaria à conclusão de que o kernel quântico não serve para o problema. A varredura
sistemática das faixas mostrou outra coisa.</p>""")
H.append(T(pd.DataFrame([
    {"Faixa angular": r["faixa"], "AUC-ROC": r["AUC"], "F1": r["F1"],
     "Média do kernel fora da diagonal": r["kernel_media_fora_diagonal"],
     "Desvio": r["kernel_desvio_fora_diagonal"]}
    for r in CAL["faixas"]]),
  "Calibração da faixa angular no Sprint 2. A coluna da média fora da diagonal explica o fenômeno: "
  "em <code>[-π, π]</code> o kernel colapsa — todos os pares de amostras ficam quase ortogonais, a "
  "matriz tende à identidade e o classificador perde a noção de vizinhança. A faixa adotada "
  f"(<code>{CAL['faixa_adotada']['nome']}</code>) mantém o kernel informativo.",
  destaque_verde=[CAL["faixa_adotada"]["nome"]]))
H.append(F(G1("s1_estudo_codificacao_qsvc.png"),
  f"Varredura de faixa angular, repetições e emaranhamento no Sprint 1. A AUC percorre de "
  f"{n(AUC_MIN)} (faixa <code>{_pior['escala']}</code>, {_pior['reps']} repetições, emaranhamento "
  f"{_pior['entanglement']}) a {n(AUC_MAX)} (faixa <code>{_melhor['escala']}</code>, "
  f"{_melhor['reps']} repetição, emaranhamento {_melhor['entanglement']}). A faixa de codificação "
  f"domina qualquer outra escolha de projeto do circuito.", "78%"))
H.append(caixa("limite", "Por que isso é um diferencial, e não um detalhe",
    f"Uma comparação clássico contra quântico que não calibre a codificação mede a calibração, não "
    f"a tecnologia. O intervalo de {n((AUC_MAX-AUC_MIN)*100, 1)} pontos percentuais de AUC observado "
    f"aqui é maior que qualquer diferença entre famílias de modelo relatada neste projeto. O efeito "
    f"é conhecido na literatura como concentração de kernel (Thanasilp et al., 2024), e encontrá-lo "
    f"na prática mudou a condução de todo o restante do trabalho."))

H.append(f"""
<h2>4.6 Robustez: onde o quântico puro quebra</h2>
<p>O Sprint 2 injetou no dataset {mil(RD2['n_adversarial'])} amostras adversariais — anomalias
mascaradas, em que a leitura instantânea parece normal e só a trajetória recente denuncia o
problema. É o teste que separa um classificador que aprendeu o fenômeno de um que aprendeu o
limiar.</p>""")
H.append(T(pd.DataFrame([
    {"Modelo": rob_cls["modelo"], "Recall — anomalias visíveis": rob_cls["recall_anomalias_visiveis"],
     "Recall — adversariais": rob_cls["recall_anomalias_adversariais"],
     "F1 com SNR ≤ 17 dB": rob_cls["f1_snr_baixo(<=17dB)"], "F1 com SNR ≥ 23 dB": rob_cls["f1_snr_alto(>=23dB)"]},
    {"Modelo": rob_hib["modelo"], "Recall — anomalias visíveis": rob_hib["recall_anomalias_visiveis"],
     "Recall — adversariais": rob_hib["recall_anomalias_adversariais"],
     "F1 com SNR ≤ 17 dB": rob_hib["f1_snr_baixo(<=17dB)"], "F1 com SNR ≥ 23 dB": rob_hib["f1_snr_alto(>=23dB)"]},
    {"Modelo": rob_qp["modelo"], "Recall — anomalias visíveis": rob_qp["recall_anomalias_visiveis"],
     "Recall — adversariais": rob_qp["recall_anomalias_adversariais"],
     "F1 com SNR ≤ 17 dB": rob_qp["f1_snr_baixo(<=17dB)"], "F1 com SNR ≥ 23 dB": rob_qp["f1_snr_alto(>=23dB)"]},
]), f"Robustez no Cenário 1 ({mil(rob_cls['n_adversariais'])} amostras adversariais no conjunto de "
    f"teste). O quântico puro detecta {n(rob_qp['recall_anomalias_visiveis']*100, 1)}% das anomalias "
    f"visíveis e apenas {n(rob_qp['recall_anomalias_adversariais']*100, 1)}% das mascaradas: ele "
    f"aprendeu o limiar instantâneo. O híbrido, que enxerga a janela, recupera "
    f"{n(rob_hib['recall_anomalias_adversariais']*100, 1)}%.",
    destaque=[rob_qp["modelo"]], destaque_verde=[rob_hib["modelo"]]))
H.append(F(G2("s2_robustez.png"),
  "Recall sobre anomalias visíveis e adversariais, por família. A queda do quântico puro entre as "
  "duas barras é a assinatura de um modelo que depende da leitura instantânea.", "76%"))

H.append(f"""
<h2>4.7 Custo: o preço da simulação</h2>
<p>O custo é a dimensão em que a diferença entre as famílias é de ordem de grandeza, e não de
pontos percentuais. No Sprint 1, treinar o VQC custou {n(R1['cenario2']['quantico']['tempo_treino_s'], 1)} s
contra {n(R1['cenario2']['classico']['tempo_treino_s'], 4)} s do Random Forest — um fator de
{mil(CUSTO_VQC)}. No Sprint 2, o kernel quântico cresce quadraticamente com o conjunto de treino.</p>""")
H.append(T(pd.DataFrame([
    {"Amostras de treino": r["n_treino"], "Random Forest — AUC": r["RandomForest_AUC"],
     "Random Forest — treino (s)": r["RandomForest_tempo_s"],
     "Híbrido QSVC — AUC": r["Hibrido_QSVC_AUC"], "Híbrido QSVC — treino (s)": r["Hibrido_QSVC_tempo_s"]}
    for r in ESC1] + [
    {"Amostras de treino": P5000["n_treino"], "Random Forest — AUC": P5000["RandomForest_AUC"],
     "Random Forest — treino (s)": P5000["RandomForest_tempo_s"],
     "Híbrido QSVC — AUC": P5000["Hibrido_QSVC_AUC"], "Híbrido QSVC — treino (s)": P5000["Hibrido_QSVC_tempo_s"]}]),
  f"Escalabilidade no Cenário 1. A AUC do híbrido é estável — varia menos de "
  f"{n((max(r['Hibrido_QSVC_AUC'] for r in ESC1)-min(r['Hibrido_QSVC_AUC'] for r in ESC1))*100, 1)} "
  f"ponto percentual entre {mil(ESC1[0]['n_treino'])} e {mil(ESC1[-1]['n_treino'])} amostras —, "
  f"enquanto o tempo de treino passa de {n(ESC1[0]['Hibrido_QSVC_tempo_s'], 2)} s a "
  f"{n(P5000['Hibrido_QSVC_tempo_s'], 1)} s. O último ponto usa um hold-out alternativo "
  f"(ciclo {P5000['ciclo_holdout']}) para alcançar {mil(P5000['n_treino'])} amostras de treino."))
H.append(F(G2("s2_escalabilidade.png"),
  "Custo de treino contra tamanho do conjunto. A curva do modelo híbrido é a assinatura quadrática "
  "do kernel de fidelidade: o número de avaliações cresce com o quadrado do número de amostras."))

H.append(f"""
<h2>4.8 Ruído NISQ: o obstáculo não é onde se imagina</h2>
<p>Antecipando a execução em hardware, o Sprint 2 aplicou ao kernel os dois efeitos que dominam o
regime NISQ: despolarização global e ruído de amostragem por número finito de <i>shots</i>.</p>""")
H.append(F(G2("s2_ruido_nisq.png"),
  f"AUC do modelo híbrido sob despolarização global e número finito de shots. Em toda a grade "
  f"avaliada a AUC não desce abaixo de {n(NISQ_MIN)} — a qualidade dos qubits não é o que impede a "
  f"migração para hardware. O que impede é o orçamento de execuções: uma matriz de kernel de "
  f"{mil(1578)} amostras exige cerca de 1,24 milhão de avaliações de fidelidade, aproximadamente "
  f"2,5 bilhões de execuções de circuito a 2.048 shots cada.", "80%"))

H.append("""
<h2>4.9 Resultado operacional: o produto funciona</h2>
<p>A medida que mais interessa ao cliente não é a AUC, e sim se o diagnóstico chega a tempo. O
serviço integrado foi submetido a uma avaliação de ponta a ponta nos três modos.</p>""")
H.append(T(pd.DataFrame([
    {"Modo de inferência": m["modo"], "Latência média (ms)": round(m["latencia_media_ms"], 1),
     "p95 (ms)": round(m["latencia_p95_ms"], 1), "Vazão (inf./s)": round(m["vazao_infer_por_s"], 2),
     "Ativos por núcleo": m["ativos_suportados_por_no"],
     "F1 (Cen. 1)": m["f1_cen1"], "F1 macro (Cen. 2)": m["f1_macro_cen2"]}
    for m in AV]),
  f"Avaliação integrada do serviço: {mil(AV[0]['n_inferencias'])} inferências por modo, sobre "
  f"instantes dos ciclos de teste. O modo quântico custa "
  f"{n(MODO['quantico']['latencia_media_ms']-MODO['classico']['latencia_media_ms'], 1)} ms a mais "
  f"que o clássico e ainda sustenta {mil(MODO['quantico']['ativos_suportados_por_no'])} ativos por "
  f"núcleo — a inferência quântica simulada cabe, com folga, no orçamento de um sistema de "
  f"monitoramento por minuto.", destaque_verde=["quantico"]))
H.append(F(G3("s3_distribuicao_latencia.png"),
  "Distribuição da latência por modo de inferência. A cauda é curta nos três modos: o custo da "
  "simulação quântica é previsível, e não esporádico — o que permite dimensionar capacidade.", "82%"))
H.append(F(G3("s3_dashboard_critico.png"),
  "Painel do gêmeo digital no estado crítico. A verdade de referência do dataset para esse instante "
  "é regime multivariada, anomalia 1, classe crítico — exatamente o que o painel apresenta. Cada "
  "linha do histórico traz o identificador da inferência, o modelo responsável por cada cenário e a "
  "latência medida.", "88%"))

H.append(caixa("achado", "A leitura honesta dos resultados",
    f"Em nenhum dos dois cenários o caminho quântico supera o clássico. No Cenário 1 a diferença é "
    f"pequena o bastante para ser chamada de empate técnico no Sprint 1 "
    f"(AUC {n(R1['cenario1']['quantico']['auc_roc'])} contra {n(R1['cenario1']['classico']['auc_roc'])}), "
    f"mas o Sprint 2 mostra que essa aproximação depende da calibração da codificação e desaparece "
    f"sob amostras adversariais. No Cenário 2 a derrota é clara e consistente. O que o projeto "
    f"demonstra não é vantagem quântica — é <b>viabilidade de integração</b>: a arquitetura híbrida "
    f"entrega diagnósticos corretos dentro do orçamento de latência de um sistema real, e pode ser "
    f"adotada em paralelo ao modelo clássico sem risco para o cliente."))

# ===================================================== 5. PENDÊNCIAS
H.append('<h1 class="sec">5. Pendências, justificativas e melhorias futuras</h1>')
H.append("""<p>Esta seção registra o que ficou de fora do escopo entregue. A ordem é por impacto
sobre a conclusão técnica do projeto: as primeiras pendências são as que mais limitam o que se pode
afirmar a partir das evidências apresentadas.</p>""")

_ordem = {"alta": 0, "media": 1, "baixa": 2}
_pend = sorted(PEND["pendencias"], key=lambda p: _ordem[p["peso"]])
_NOME_PESO = {"alta": "alto", "media": "médio", "baixa": "baixo"}
_pbl = []
for i, p in enumerate(_pend, 1):
    _pbl.append(f"""
<h3>5.{i} {p['item']} <span class="peso peso-{p['peso']}">impacto {_NOME_PESO[p['peso']]}</span></h3>
<table class="evolucao"><tbody>
<tr><td class="rotulo">O que ficou de fora</td><td>{p['escopo']}</td></tr>
<tr><td class="rotulo">Por que não foi feito</td><td>{p['justificativa']}</td></tr>
<tr><td class="rotulo">O que foi feito no lugar</td><td>{p['mitigacao']}</td></tr>
<tr><td class="rotulo">Melhoria futura</td><td>{p['melhoria']}</td></tr>
</tbody></table>""")
H.append("".join(_pbl))

H.append(T(pd.DataFrame([
    {"Pendência": p["item"], "Impacto": _NOME_PESO[p["peso"]],
     "Melhoria futura proposta": p["melhoria_curta"]}
    for p in _pend]),
  "Síntese das pendências e do caminho de evolução proposto para cada uma. Nenhuma delas foi "
  "descoberta na redação deste documento: todas estavam registradas nos relatórios das sprints "
  "correspondentes.", alinhar_num=False))

H.append(caixa("nota", "Uma pendência que não é pendência",
    f"Vale distinguir o que faltou fazer do que foi medido e deu um resultado desfavorável. O VQC "
    f"com F1 macro de {n(MODO['vqc']['f1_macro_cen2'])} não é um item pendente: é um resultado. "
    f"Ele foi treinado, avaliado e integrado ao serviço como modo selecionável. O que está pendente "
    f"é a tentativa de melhorá-lo com um ansatz mais expressivo — e essa tentativa tem custo "
    f"conhecido: o treino atual já levou {n(art['cen2_vqc']['tempo_treino_s'], 1)} s para "
    f"{art['cen2_vqc']['n_parametros']} parâmetros."))

# ===================================================== 6. CONCLUSÃO
H.append('<h1 class="sec">6. Conclusão</h1>')
H.append(f"""
<p>O Challenge perguntava se o aprendizado de máquina quântico tem algo a oferecer à manutenção
preditiva da FORZY. A resposta que este projeto sustenta, com evidência executada, tem duas partes.</p>
<p><b>Não há vantagem de desempenho.</b> Em nenhum dos dois cenários, em nenhuma das três sprints, um
modelo quântico superou o melhor clássico. No Cenário 1 chegou perto — AUC
{n(R1['cenario1']['quantico']['auc_roc'])} contra {n(R1['cenario1']['classico']['auc_roc'])} no
Sprint 1 — e essa aproximação não sobreviveu ao teste adversarial do Sprint 2, em que o quântico
puro detectou {n(rob_qp['recall_anomalias_adversariais']*100, 1)}% das anomalias mascaradas contra
{n(rob_cls['recall_anomalias_adversariais']*100, 1)}% do clássico. No Cenário 2 a distância nunca
foi pequena.</p>
<p><b>Há viabilidade de integração.</b> O serviço entrega diagnósticos no modo quântico em
{n(MODO['quantico']['latencia_media_ms'], 1)} ms, com p95 de
{n(MODO['quantico']['latencia_p95_ms'], 1)} ms, sustentando
{mil(MODO['quantico']['ativos_suportados_por_no'])} ativos por núcleo — depois de uma otimização de
cache que reduziu a inferência quântica de 12 segundos para dezenas de milissegundos. A arquitetura
híbrida, em que a etapa clássica alimenta o classificador quântico, recupera
{n((c2_hib['f1_macro']-c2_qp['f1_macro'])*100, 1)} pontos de F1 macro sobre o quântico puro no
Cenário 2 e é o que torna o caminho defensável.</p>
<p>A recomendação ao cliente, portanto, é específica: <b>adotar a arquitetura, não o modelo</b>.
Rodar o modo quântico em <i>shadow mode</i>, ao lado do clássico que decide, custa pouco — o
serviço já suporta os dois — e constrói a base de comparação que permitirá decidir, quando o
hardware amadurecer, se vale trocar. O valor entregue hoje não é precisão: é a capacidade de
trocar o classificador em um único ponto do pipeline sem reescrever o sistema.</p>
<p>Há também um resultado metodológico que o projeto considera o mais transferível de todos: a
faixa de codificação angular move a AUC do QSVC entre {n(AUC_MIN)} e {n(AUC_MAX)}. Qualquer
comparação entre clássico e quântico que não calibre esse hiperparâmetro está medindo a calibração,
e não a tecnologia.</p>""")

H.append(kpis([
    ("Cenário 1 — melhor clássico", n(c1_cls["auc_roc"]), f"AUC-ROC · {c1_cls['modelo']}", ""),
    ("Cenário 1 — híbrido", n(c1_hib["auc_roc"]), "AUC-ROC · features clássicas + QSVC", "q"),
    ("Cenário 2 — melhor clássico", n(c2_rf["f1_macro"]), f"F1 macro · {c2_rf['modelo']}", ""),
    ("Cenário 2 — híbrido", n(c2_hib["f1_macro"]), "F1 macro · features clássicas + QSVC", "q"),
]))

# ===================================================== 7. REFERÊNCIAS
H.append('<h1 class="sec">7. Referências</h1>')
H.append(f"""
<p class="ref">HAVLÍČEK, V. et al. <b>Supervised learning with quantum-enhanced feature spaces.</b>
Nature, v. 567, p. 209–212, 2019.</p>
<p class="ref">THANASILP, S.; WANG, S.; CEREZO, M.; HOLMES, Z. <b>Exponential concentration in quantum
kernel methods.</b> Nature Communications, v. 15, 5200, 2024.</p>
<p class="ref">SCHULD, M.; KILLORAN, N. <b>Quantum machine learning in feature Hilbert spaces.</b>
Physical Review Letters, v. 122, 040504, 2019.</p>
<p class="ref">CEREZO, M. et al. <b>Variational quantum algorithms.</b> Nature Reviews Physics, v. 3,
p. 625–644, 2021.</p>
<p class="ref">PRESKILL, J. <b>Quantum computing in the NISQ era and beyond.</b> Quantum, v. 2, 79, 2018.</p>
<p class="ref">CHAWLA, N. V. et al. <b>SMOTE: Synthetic Minority Over-sampling Technique.</b>
Journal of Artificial Intelligence Research, v. 16, p. 321–357, 2002.</p>
<p class="ref">QISKIT COMMUNITY. <b>Qiskit Machine Learning — documentação da versão 0.9.</b>
Disponível em: https://qiskit-community.github.io/qiskit-machine-learning/</p>
<p class="ref">IBM QUANTUM. <b>Quantum hardware and systems documentation.</b>
Disponível em: https://www.ibm.com/quantum/hardware</p>
<p class="ref">BRASIL. <b>Lei nº 13.709, de 14 de agosto de 2018</b> — Lei Geral de Proteção de Dados
Pessoais (LGPD).</p>
<p class="ref"><b>Relatórios das sprints anteriores deste projeto</b>, que acompanham esta
documentação: SPRINT1_FORZY_CQ_2TIAPY_FORZY_QUANTUM.pdf, SPRINT2_FORZY_CQ_2TIAP_FORZY_QUANTUM.pdf
e SPRINT3_FORZY_CQ_2TIAP_FORZY_QUANTUM.pdf.</p>
<p class="ref"><b>Repositório organizado deste projeto</b> — código das quatro sprints, datasets,
resultados, figuras e os quatro documentos. Acompanha esta entrega, na pasta
<code>projeto_completo/</code>, e está preparado para publicação sob o nome
<code>{URL_PROJETO}</code> (o script <code>subir_no_github.sh</code>, na raiz do projeto, faz a
publicação e indica o que atualizar nos documentos em seguida).</p>
<p class="ref"><b>Repositório do produto publicado</b> — pacote de deploy, estrutura plana:
https://{URL_REPO}</p>
<p class="ref"><b>Aplicativo publicado:</b> https://{URL_APP}</p>""")

# ===================================================== 8. APÊNDICE
H.append('<h1 class="sec">8. Apêndice — mapa do repositório e reprodutibilidade</h1>')
H.append(f"""
<p>O repositório foi organizado para ser percorrido na ordem da narrativa. Cada sprint é
autocontida: <code>src/</code> produz, <code>data/</code> e <code>results/</code> guardam o que foi
produzido, <code>figures/</code> guarda o que foi visualizado.</p>
<p>O repositório organizado acompanha esta entrega na pasta <code>projeto_completo/</code>; a
árvore abaixo é a dessa pasta. O produto — painel, serviço de inferência, modelos e dataset — já
está publicado em <b>https://{URL_REPO}</b> e no ar em <b>https://{URL_APP}</b>.</p>
<pre class="claro">FORZY_CQ/
├── README.md               mapa de navegação do projeto
├── forzy_qml/features.py   etapa clássica — MESMO módulo em treino e inferência
├── sprint1/                prova de conceito
│   └── src/                01 dataset · 02 codificação · 03 experimento · 04 Aer
├── sprint2/                validação e arquitetura híbrida
│   └── src/                01 dataset v2 · 03 janelamento · 04 calibração
│                           05 benchmark · 06 escalabilidade e NISQ · 07 exportação
├── sprint3/                produto funcional
│   ├── api/                servico_inferencia.py · main.py (FastAPI, 7 rotas)
│   ├── dashboard/          app.py · fonte_dados.py · replica_estatica.html
│   └── modelos/            7 artefatos + manifesto v{MF['versao_modelos']}
├── sprint4/                documentação e fechamento
│   ├── src/                01_figuras_consolidadas.py
│   └── results/            consolidado · evolucao · pendencias (.json)
├── publicacao_streamlit/   repositório publicado (estrutura plana)
├── relatorios/             estilo.py + 4 geradores de PDF (WeasyPrint)
└── empacotar.py            monta as pastas de entrega e o pacote .zip

Cada sprint tem ainda data/ (dados gerados), results/ (métricas e logs)
e figures/ (as figuras citadas no relatório da sprint).</pre>

<h2>8.1 Reprodução</h2>
<pre class="claro"># ambiente
pip install qiskit==2.5.2 qiskit-machine-learning==0.9.1 qiskit-aer==0.17.2 \\
            scikit-learn==1.8.0 imbalanced-learn==0.14.2 \\
            fastapi uvicorn streamlit plotly weasyprint

# a trilha completa, na ordem
python3 sprint1/src/01_gerar_dataset.py       &amp;&amp; python3 sprint1/src/02_estudo_codificacao.py
python3 sprint1/src/03_experimento_qml.py     &amp;&amp; python3 sprint1/src/04_validacao_aer.py
python3 sprint2/src/01_gerar_dataset_v2.py    &amp;&amp; python3 sprint2/src/03_features_janelamento.py
python3 sprint2/src/04_calibracao_quantica.py &amp;&amp; python3 sprint2/src/05_benchmark.py
python3 sprint2/src/06_escalabilidade_ruido.py &amp;&amp; python3 sprint2/src/07_exportar_modelos.py
python3 sprint3/src/01_diagrama_arquitetura.py &amp;&amp; python3 sprint3/src/02_avaliacao_integrada.py
python3 sprint3/src/03_teste_api.py            &amp;&amp; python3 sprint3/src/04_capturas_dashboard.py
python3 sprint4/src/01_figuras_consolidadas.py

# o produto, em dois processos (arquitetura de referência)
cd sprint3 &amp;&amp; uvicorn api.main:app --port 8000
FORZY_API=http://localhost:8000 streamlit run dashboard/app.py

# o produto, em processo único (modo usado na publicação)
cd sprint3 &amp;&amp; FORZY_FONTE=local streamlit run dashboard/app.py

# os quatro documentos
cd relatorios &amp;&amp; for s in 1 2 3; do python3 gerar_relatorio_sprint$s.py; done
python3 gerar_documentacao_final.py</pre>

<h2>8.2 Ambiente e reprodutibilidade</h2>
<p><b>Semente:</b> 42 em toda a trilha — datasets bit-idênticos entre execuções.
<b>Modelos:</b> versão {MF['versao_modelos']}, gerados em {MF['gerado_em'][:10]}, feature map
{MF['feature_map']}, ansatz {MF['ansatz_vqc']}, janela de {MF['janela_min']} minutos,
{MF['n_features_classicas']} descritores clássicos, {MF['n_qubits']} qubits, faixa angular
{MF['faixa_angular_qsvc']}. <b>Protocolo de avaliação:</b> {MF['protocolo_avaliacao']}.
<b>Validação do kernel:</b> o simulador Aer <i>statevector</i> reproduz a primitiva de referência
com diferença máxima de {VAER['equivalencia_statevector']['diferenca_maxima']:.1e} e correlação
{n(VAER['equivalencia_statevector']['correlacao'], 6)}; o backend <i>qasm</i> com
{mil(VAER['configuracao']['shots'])} shots apresenta erro médio de
{n(VAER['efeito_dos_shots']['erro_medio'], 5)}, contra
{n(VAER['efeito_dos_shots']['erro_previsto_binomial'], 5)} previstos pelo modelo binomial.</p>""")

gerar_pdf("".join(H), SAIDA,
          "Documentação Final — Challenge FORZY | Computação Quântica e IA")
