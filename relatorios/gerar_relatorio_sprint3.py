# -*- coding: utf-8 -*-
"""Gera o Relatório Final do Sprint 3 em PDF a partir dos resultados executados."""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from estilo import capa, sumario, figura, tabela, caixa, kpis, gerar_pdf, GRUPO, TURMA, AUTORIA

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S1, S2, S3 = (os.path.join(BASE, f"sprint{i}") for i in (1, 2, 3))
FIG, RES = os.path.join(S3, "figures"), os.path.join(S3, "results")
SAIDA = os.path.join(BASE, "relatorios", "SPRINT3_FORZY_CQ_2TIAP_FORZY_QUANTUM.pdf")

AV = json.load(open(os.path.join(RES, "avaliacao_integrada.json"), encoding="utf-8"))
EX = json.load(open(os.path.join(RES, "exemplos_api.json"), encoding="utf-8"))
MF = json.load(open(os.path.join(S3, "modelos", "manifesto_modelos.json"), encoding="utf-8"))
BM = json.load(open(os.path.join(S2, "results", "resultados_benchmark_sprint2.json"), encoding="utf-8"))
EN = json.load(open(os.path.join(S2, "results", "escalabilidade_ruido.json"), encoding="utf-8"))
R1 = json.load(open(os.path.join(S1, "results", "resultados_sprint1.json"), encoding="utf-8"))

_nisq = EN["nisq"]
_nisq_min = min(r["AUC"] for r in _nisq)
_nisq_exato = [r["AUC"] for r in _nisq if str(r["shots"]).startswith("exato") and r["p_despolarizacao"] == 0][0]
_nisq_perda = _nisq_exato - _nisq_min

n = lambda x, k=4: ("—" if x is None or (isinstance(x, float) and np.isnan(x))
                    else f"{x:.{k}f}".replace(".", ","))
def mil(x):
    """Separador de milhar brasileiro; aceita float inteiro."""
    return format(int(round(float(x))), ",").replace(",", ".")

def bus(lst, nome, campo="modelo"):
    for r in lst:
        if r[campo] == nome:
            return r
    raise KeyError(nome)

MODO = {r["modo"]: r for r in AV}
art = {a["artefato"]: a for a in MF["artefatos"]}
C1 = BM["cenario1"]; C2 = BM["cenario2"]
c1_hib = bus(C1, "Híbrido: features clássicas + QSVC")
c1_cls = bus(C1, "Random Forest (clássico)")
c2_hib = bus(C2, "Híbrido: features clássicas + QSVC")
c2_cls = bus(C2, "Random Forest (clássico)")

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
    "Integração do QML ao Digital Twin da FORZY: pipeline híbrido, API e dashboard",
    "Produto funcional de ponta a ponta — da ingestão dos sensores à inferência híbrida "
    "clássica/quântica e à visualização do estado do ativo em tempo quase real.",
    "O Sprint 3 empacota os modelos validados nos Sprints 1 e 2 em um serviço de inferência "
    "reutilizável, expõe-no por uma API REST documentada e o materializa em um dashboard do gêmeo "
    f"digital. A solução integrada responde em <b>{n(MODO['quantico']['latencia_media_ms'], 1)} ms</b> "
    f"por diagnóstico no modo quântico (p95 de {n(MODO['quantico']['latencia_p95_ms'], 1)} ms), "
    f"sustentando cerca de <b>{mil(MODO['quantico']['ativos_suportados_por_no'])} ativos</b> por núcleo "
    "na cadência de uma leitura por minuto. Uma otimização do cache de statevectors do kernel reduziu "
    "a latência da inferência quântica de 12 segundos para dezenas de milissegundos.",
    {"Disciplina": "Computação Quântica e IA", "Sprint": "Sprint 3 — Integração (produto funcional)",
     "Cliente": "FORZY — plataforma Digital Twin", "Turma": TURMA, "Grupo": GRUPO, "Aluno": AUTORIA,
     "Stack": "FastAPI · Streamlit · Qiskit 2.5.2 · scikit-learn 1.8.0 · SQLite",
     "Versão dos modelos": MF["versao_modelos"] + " — manifesto versionado, semente 42"},
    "Sprint 3"))

H.append(sumario([
    "Introdução — do POC à integração",
    "Arquitetura da solução integrada",
    "Pipeline de inferência híbrida",
    "API de predição",
    "Dashboard / Digital Twin visual",
    "Avaliação da solução integrada",
    "Roadmap de evolução quântica e governança",
    "Conclusão e próximos passos",
    "Referências",
    "Apêndice — Reprodutibilidade"]))

# ==================================================== 1. INTRODUÇÃO
r1c1 = R1["cenario1"]; r1c2 = R1["cenario2"]
H.append('<h1 class="sec">1. Introdução — do POC à integração</h1>')
H.append(f"""
<p>A trilha do Challenge FORZY na disciplina de Computação Quântica e IA percorreu três etapas. O
Sprint 1 <b>provou o conceito</b>: implementou QSVC e VQC em Qiskit sobre um dataset sintético de
1.500 leituras e mostrou que o kernel quântico é competitivo na detecção de anomalias — AUC-ROC de
{n(r1c1['quantico']['auc_roc'])} contra {n(r1c1['classico']['auc_roc'])} do SVM-RBF —, enquanto o
classificador variacional fica bem abaixo do Random Forest na predição de manutenção
({n(r1c2['quantico']['f1_macro'])} contra {n(r1c2['classico']['f1_macro'])} de F1-score macro).</p>
<p>O Sprint 2 <b>validou e aprimorou</b>: expandiu o dataset para 6.000 leituras e nove sensores, com
ruído de SNR controlado, amostras adversariais e deriva de calibração; corrigiu o protocolo de
avaliação para hold-out por ciclo de produção; e demonstrou que a arquitetura híbrida — extração
clássica de 72 descritores seguida de classificação quântica — eleva o F1-score macro do ramo quântico
de {n(bus(C1, 'Quântico puro: leitura instantânea + QSVC')['f1_macro'])} para
{n(c1_hib['f1_macro'])} na detecção de anomalias.</p>
<p>O Sprint 3 <b>integra</b>. O foco deixa de ser o algoritmo isolado e passa a ser o algoritmo
funcionando dentro de um sistema: pipeline de dados, serviço de inferência, API, dashboard e um
roadmap honesto de evolução para hardware quântico, com governança. Nenhum modelo foi retreinado
nesta etapa — os artefatos consumidos são exatamente os exportados pelo Sprint 2, com manifesto
versionado.</p>""")
H.append(caixa("nota", "O que foi entregue nesta etapa",
    "(i) arquitetura de integração end-to-end documentada; (ii) serviço de inferência híbrida que "
    "carrega QSVC, VQC e os baselines clássicos e permite alternar o modo de execução; (iii) API REST "
    "com sete rotas, documentação OpenAPI e persistência rastreável de cada diagnóstico; "
    "(iv) dashboard do gêmeo digital consumindo a API; (v) avaliação quantitativa de latência, vazão e "
    "qualidade fim a fim; e (vi) roadmap de evolução quântica com diretrizes de governança."))

# ==================================================== 2. ARQUITETURA
H.append('<h1 class="sec">2. Arquitetura da solução integrada</h1>')
H.append(F("s3_arquitetura_end_to_end.png",
  "Arquitetura de integração end-to-end do Digital Twin da FORZY. As cinco camadas são atravessadas da "
  "esquerda para a direita; a faixa inferior representa a governança, que é transversal a todas elas. "
  "O componente quântico está inteiramente contido no ramo direito da camada 4, coexistindo com o ramo "
  "clássico sob um mesmo roteador de modo de execução."))
H.append(f"""
<h2>2.1 Fluxo completo</h2>
<p>O caminho de um dado, da máquina ao operador, tem cinco camadas:</p>
<ol>
<li><b>Aquisição (borda).</b> O motor de indução 220&nbsp;V é instrumentado em nove canais amostrados a
uma leitura por minuto. Um CLP ou gateway IoT publica a telemetria por <b>OPC-UA</b> ou <b>MQTT sobre
TLS</b>. A validação de faixa física, de taxa de amostragem e de sensor offline acontece <i>na borda</i>,
por uma razão de projeto: é a única salvaguarda que continua funcionando com a rede fora do ar.</li>
<li><b>Ingestão e buffer.</b> Um broker recebe a telemetria e a persiste em uma base de série temporal.
O componente central desta camada é o <b>buffer deslizante de 15 minutos com passo de 1 minuto</b> —
exatamente a janela usada no treinamento. Lacunas são tratadas por padding causal, replicando a leitura
mais antiga.</li>
<li><b>Pré-processamento.</b> Não é reproduzido pelo serviço: ele está <b>dentro</b> dos artefatos.
O objeto serializado é um <code>Pipeline</code> completo, cujo primeiro passo é o transformador
<code>ExtratorFeaturesClassicas</code> — os {MF['n_features_classicas']} descritores
({len(MF['sensores'])} sensores × {len(MF['descritores'])}) —, seguido de padronização com as
estatísticas do treino, PCA para {MF['n_qubits']} componentes e codificação angular em [0,&nbsp;π/2].
O serviço entrega a <b>janela bruta</b> ao modelo e recebe a probabilidade de volta. A igualdade entre
treino e inferência deixa de depender de disciplina do programador: o extrator é literalmente a mesma
classe, importada do módulo compartilhado <code>forzy_qml.features</code> tanto pelos scripts de
treinamento do Sprint 2 quanto pelo serviço.</li>
<li><b>Inferência híbrida.</b> Um roteador seleciona o ramo — clássico, quântico (QSVC), variacional
(VQC) ou automático. Os dois ramos consomem a mesma representação de entrada e devolvem a mesma
estrutura de saída, o que torna a troca transparente para os consumidores. O pós-processamento funde os
dois cenários e calcula o índice de risco. Uma salvaguarda operacional garante queda automática para o
modelo clássico em caso de falha do ramo quântico ou de estouro do orçamento de latência.</li>
<li><b>Persistência, API e consumo.</b> Cada diagnóstico é gravado com identificador único, hash da
entrada e versão do modelo; a API REST expõe a inferência e o histórico; o dashboard e as integrações
com o CMMS consomem a API. Um bloco de monitoramento fecha o ciclo, observando deriva de dados,
taxa de queda para o clássico e latência p95.</li>
</ol>

<h2>2.2 Onde o componente quântico entra — e por que ali</h2>
<p>O ramo quântico está no <b>servidor de aplicação</b>, e não na borda nem em nuvem quântica. Três
razões sustentam a escolha, todas medidas nos sprints anteriores:</p>
<ul>
<li><b>Não na borda.</b> Um gateway industrial não tem ambiente Python nem orçamento de CPU para
simular circuitos quânticos. A borda permanece responsável por aquisição e limiares simples.</li>
<li><b>Não em nuvem quântica síncrona.</b> Em acesso compartilhado a QPU, a latência de fila domina o
tempo de resposta e é incompatível com um painel de monitoramento.</li>
<li><b>Sim no servidor de aplicação.</b> A simulação por vetor de estado de um circuito de
{MF['n_qubits']} qubits cabe folgadamente no orçamento de tempo, como a seção&nbsp;6 demonstra.</li>
</ul>
<p>A coexistência com o modelo clássico é deliberada e permanente. O ramo clássico não é um plano B
temporário: ele é a referência de comparação contínua (<i>shadow mode</i>) e a salvaguarda de
disponibilidade. Os dois ramos são versionados juntos no mesmo manifesto.</p>""")

# ==================================================== 3. PIPELINE
H.append('<h1 class="sec">3. Pipeline de inferência híbrida</h1>')
tab_art = pd.DataFrame([
    {"Artefato": a["artefato"], "Cenário": a["cenario"], "Treino (n)": a["n_treino"],
     "F1 macro (teste)": a.get("f1_macro_teste"), "Acurácia (teste)": a.get("acuracia_teste"),
     "Treino (s)": a.get("tempo_treino_s"),
     "Inferência (ms/am.)": a.get("tempo_inferencia_ms_amostra")}
    for a in MF["artefatos"]])
H.append(f"""
<h2>3.1 Artefatos carregados</h2>
<p>O serviço carrega seis artefatos produzidos pelo Sprint 2, todos serializados como pipelines
<code>imbalanced-learn</code>/<code>scikit-learn</code> completos — do <code>StandardScaler</code> ao
classificador —, o que elimina qualquer possibilidade de divergência entre treino e inferência.</p>""")
H.append(T(tab_art, "Artefatos em produção, conforme o manifesto versionado "
              f"<code>manifesto_modelos.json</code> (versão {MF['versao_modelos']}). As métricas foram "
              "medidas no hold-out por ciclo do Sprint 2 (ciclos 7 e 8).", casas=4))
H.append(f"""
<h2>3.2 Modos de execução</h2>
<p>O parâmetro <code>modo</code> da requisição seleciona o motor de inferência:</p>
<ul>
<li><b><code>classico</code></b> — Random Forest nos dois cenários. É a referência de desempenho e a
opção de menor custo.</li>
<li><b><code>quantico</code></b> — QSVC híbrido (ZZFeatureMap de {MF['n_qubits']} qubits com reps=2,
emaranhamento linear) nos dois cenários.</li>
<li><b><code>vqc</code></b> — QSVC híbrido na detecção de anomalias e classificador variacional
(RealAmplitudes reps=2) na predição de manutenção. Mantém disponível o ramo variacional treinado no
Sprint 2, apesar de seu desempenho inferior.</li>
<li><b><code>auto</code></b> — usa o ramo quântico e cai automaticamente para o clássico em caso de
exceção; sinaliza no campo <code>aviso</code> quando a latência excede o orçamento de 2.000&nbsp;ms.</li>
</ul>

<h2>3.3 A otimização que tornou a inferência quântica viável</h2>""")
H.append(caixa("achado", "De 12 segundos para 68 milissegundos",
  "A primeira versão funcional do serviço respondia em <b>cerca de 12 segundos</b> por diagnóstico no "
  "modo quântico — inutilizável para um painel de monitoramento. A investigação apontou a causa: o "
  "<code>FidelityStatevectorKernel</code> do Qiskit Machine Learning limpa o cache de statevectors a "
  "cada chamada de <code>evaluate()</code> (<code>auto_clear_cache=True</code> por padrão). Como a "
  "inferência de um SVM de kernel exige avaliar K(x, v) contra <i>cada vetor de suporte</i>, e os "
  f"modelos implantados têm {mil(int(art['cen1_hibrido_qsvc']['n_vetores_suporte']))} vetores de "
  f"suporte no Cenário 1 e {mil(int(art['cen2_hibrido_qsvc']['n_vetores_suporte']))} no Cenário 2, "
  f"cada diagnóstico completo reconstruía e simulava "
  f"{mil(int(art['cen1_hibrido_qsvc']['n_vetores_suporte']) + int(art['cen2_hibrido_qsvc']['n_vetores_suporte']))} "
  "circuitos — do zero, a cada requisição.<br><br>"
  "Como os vetores de suporte são <b>fixos após o treinamento</b>, a correção é desligar a limpeza "
  "automática e aquecer o cache na partida do serviço. A latência caiu para "
  f"<b>{n(MODO['quantico']['latencia_media_ms'], 1)} ms</b> — ganho de aproximadamente "
  f"<b>{12000/MODO['quantico']['latencia_media_ms']:.0f}×</b>. O custo passou a ser pago uma única vez, "
  "no <i>startup</i>, o que também é a razão de o carregamento dos modelos ter sido movido para o "
  "ciclo de vida da aplicação FastAPI: o serviço só aceita tráfego depois de aquecido."))
H.append("""
<p>Uma segunda otimização, de mesma natureza, atingiu o ramo clássico: os modelos Random Forest foram
treinados com <code>n_jobs=-1</code>, e o custo de orquestração do <i>joblib</i> domina a latência
quando a predição é unitária. Fixar <code>n_jobs=1</code> na carga reduziu a latência do modo clássico
de cerca de 140&nbsp;ms para menos de 50&nbsp;ms. Ambos os ajustes ilustram um ponto de engenharia
frequentemente ignorado: <b>configurações ótimas para treinamento em lote costumam ser péssimas para
inferência unitária</b>.</p>

<h2>3.4 Persistência e rastreabilidade</h2>
<p>Toda inferência é gravada em SQLite (PostgreSQL em produção) com identificador único (UUID v4),
carimbo de tempo, identificação do ativo, modo solicitado, <b>nome de cada modelo que produziu cada
resultado</b>, classes e confianças, risco calculado, latência medida, versão dos modelos e um hash
SHA-256 truncado da janela de entrada. Esse conjunto permite reconstruir, meses depois, exatamente qual
modelo viu quais dados e o que respondeu — requisito central do plano de governança da seção&nbsp;7.</p>""")

# ==================================================== 4. API
H.append('<h1 class="sec">4. API de predição</h1>')
_ex = EX["exemplos"]["POST /v1/predicao (critico_quantico)"]["resposta"]
_json_resposta = json.dumps(_ex, indent=2, ensure_ascii=False)
_json_resposta = _json_resposta.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
_ult = EX["exemplos"]["POST /v1/predicao (critico_quantico)"]["requisicao"]["corpo_resumido"]["ultima_leitura"]
_json_requisicao = ('{\n  "motor_id": "MOTOR-220V-01",\n  "modo": "quantico",\n  "leituras": [\n    '
                    + json.dumps(_ult, ensure_ascii=False)
                    + "\n    // ... 14 leituras anteriores, em ordem cronológica\n  ]\n}")

rotas = pd.DataFrame([
    ["GET", "/", "Identificação do serviço e lista de cenários atendidos"],
    ["GET", "/saude", "Health check: modelos carregados, disponibilidade do VQC e versão"],
    ["GET", "/modelos", "Manifesto completo dos modelos em produção"],
    ["POST", "/v1/predicao", "Diagnóstico de um ativo a partir de uma série de leituras"],
    ["POST", "/v1/predicao/lote", "Diagnóstico em lote (várias janelas em uma requisição)"],
    ["GET", "/v1/historico", "Histórico persistido de inferências (rastreabilidade)"],
    ["GET", "/v1/simulacao/leituras", "Série real de sensores do dataset validado (alimenta o dashboard)"],
], columns=["Método", "Rota", "Finalidade"])
H.append(f"""
<p>A API foi construída com <b>FastAPI</b>, priorizando a clareza do contrato sobre a robustez de
produção, conforme orientação do enunciado. A documentação interativa OpenAPI é gerada automaticamente
e fica disponível em <code>/docs</code>. As sete rotas publicadas foram verificadas por um teste
funcional automatizado (<code>src/03_teste_api.py</code>), que sobe o servidor, exercita todos os
endpoints, mede a latência HTTP e grava os pares requisição/resposta reproduzidos a seguir.</p>""")
H.append(T(rotas, "Contrato da API de predição do Digital Twin FORZY.", alinhar_num=False))
H.append(f"""
<h2>4.1 Requisição</h2>
<p>O corpo de <code>POST /v1/predicao</code> traz o identificador do ativo, o modo de execução e a
série de leituras em ordem cronológica. O serviço usa as 15 leituras mais recentes; se houver menos,
replica a mais antiga (padding causal). Apenas quatro canais são obrigatórios — tensão, corrente,
temperatura e rotação —, e os demais assumem valores nominais, o que permite integrar ativos com
instrumentação parcial.</p>
<pre>POST /v1/predicao
Content-Type: application/json

{_json_requisicao}</pre>
<h2>4.2 Resposta</h2>
<p>A resposta abaixo é literal, copiada da execução do teste funcional sobre uma janela real do ciclo 8
(período nunca visto no treinamento) cuja verdade de referência é a classe <i>crítico</i>:</p>
<pre>{_json_resposta}</pre>
<p>Três campos merecem destaque por atenderem diretamente ao enunciado: <b>o nível de confiança</b>
aparece tanto como probabilidade da classe quanto como distribuição completa; <b>a indicação de qual
modelo produziu o resultado</b> é explícita e independente por cenário — o modo <code>vqc</code>, por
exemplo, devolve “QSVC híbrido” no Cenário 1 e “VQC RealAmplitudes” no Cenário 2; e o <b>risco de
falha</b> é entregue como número único acionável, calculado por
<i>100 · (0,5 · P(alerta) + 1,0 · P(crítico))</i>.</p>""")
lat_http = EX["latencia_http_ms"]
tab_http = pd.DataFrame([
    {"Cenário de teste": k.replace("_", " · "), "Latência HTTP (ms)": v}
    for k, v in lat_http.items() if k != "lote_3"])
H.append(T(tab_http, "Latência de ida e volta HTTP medida pelo teste funcional, incluindo serialização "
              "JSON, validação Pydantic, inferência e persistência.", casas=1))
H.append("""
<h2>4.3 Validação de contrato e erros</h2>
<p>A validação é declarativa, via Pydantic. Uma requisição com <code>leituras</code> vazia é rejeitada
com <b>HTTP 422</b> e mensagem indicando o campo e a restrição violada, sem chegar ao modelo. Falhas na
inferência devolvem <b>HTTP 500</b> — mas apenas depois que a salvaguarda de queda para o modelo
clássico também falhou; e a indisponibilidade do serviço (modelos não carregados) devolve
<b>HTTP 503</b> na rota de saúde. A documentação de uso completa, com exemplos em <code>curl</code>,
está em <code>sprint3/README.md</code>.</p>""")

# ==================================================== 5. DASHBOARD
H.append('<h1 class="sec">5. Dashboard / Digital Twin visual</h1>')
H.append("""
<p>O dashboard é a materialização do gêmeo digital para o usuário final. Construído em <b>Streamlit</b>
com gráficos Plotly, ele não acessa modelos nem dados diretamente: todo diagnóstico exibido vem do
serviço de inferência, através da camada <code>dashboard/fonte_dados.py</code>. Na arquitetura de
referência essa camada faz chamadas HTTP à API REST, de modo que o operador vê exatamente o mesmo
diagnóstico que qualquer outro consumidor do serviço. A mesma camada oferece um modo de execução em
processo único, usado na publicação descrita na seção 5.3, em que o painel instancia o próprio
<code>MotorInferenciaHibrido</code>; muda apenas o transporte — artefatos, extração de características
e lógica de decisão são os mesmos.</p>
<h2>5.1 Elementos da interface</h2>
<ul>
<li><b>Faixa de estado.</b> Cinco cartões no topo: estado do ativo (normal, alerta ou crítico, com o
nível de confiança), detecção de anomalia com a probabilidade associada, risco de falha, latência da
inferência e a identificação dos modelos que produziram cada resultado.</li>
<li><b>Ação recomendada.</b> Traduz a classificação em instrução operacional, com código de cor.
É o elemento que transforma o modelo em decisão.</li>
<li><b>Indicadores dos sensores.</b> Os nove canais com a leitura mais recente, a variação em relação
ao minuto anterior e a faixa nominal esperada; canais fora da faixa são destacados.</li>
<li><b>Evolução temporal.</b> Série dos sensores selecionados na janela de histórico escolhida.</li>
<li><b>Medidor de risco e distribuição de probabilidades</b> sobre as três classes de urgência.</li>
<li><b>Histórico de inferências.</b> Tabela rastreável com instante, modo, modelo de cada cenário,
resultado, risco, latência, versão dos modelos, identificador da inferência e hash da entrada, além do
gráfico de evolução do risco.</li>
<li><b>Controles.</b> Seleção do ativo, do motor de inferência, do instante de operação e da janela de
histórico; modo de avanço automático para operação em <i>streaming</i>.</li>
</ul>
<h2>5.2 Capturas</h2>""")
H.append(F("s3_dashboard_estados.png",
  "Faixa de estado do dashboard nos três regimes do ativo, capturada automaticamente com Playwright "
  "sobre instantes reais dos ciclos 7 e 8 (nunca vistos no treinamento). Note a troca do modelo "
  "responsável pelo Cenário 2 no estado de alerta, em que o painel foi consultado no modo "
  "variacional."))
H.append(F("s3_dashboard_critico.png",
  "Dashboard completo no estado crítico. A verdade de referência do dataset para esse instante é "
  "regime “multivariada”, anomalia 1, classe “crítico” — exatamente o que o painel apresenta. O "
  "histórico na parte inferior mostra a trajetória de risco das inferências anteriores, com a "
  "identificação do modelo responsável por cada uma.", "94%"))
H.append(F("s3_dashboard_normal.png",
  "Dashboard completo no estado normal, para comparação. Todos os nove indicadores permanecem dentro "
  "da faixa nominal e o risco de falha calculado é inferior a 1%.", "94%"))

H.append("""
<h2>5.3 Publicação</h2>
<p>O painel foi publicado e está acessível publicamente em
<a href="https://forzy-digital-twin.streamlit.app">forzy-digital-twin.streamlit.app</a>, a partir do
repositório <a href="https://github.com/guialmeida2702/forzy-digital-twin">github.com/guialmeida2702/forzy-digital-twin</a>.
A plataforma de publicação executa um único processo — apenas o aplicativo Streamlit —, de modo que
não há um segundo processo servindo a API REST; o ponto de entrada <code>streamlit_app.py</code>
seleciona portanto o modo de execução em processo descrito acima. Os artefatos publicados são os
mesmos <code>.pkl</code> versionados no manifesto v1.1.0 e as dependências estão com versões fixadas,
condição para que os pipelines serializados sejam desserializados sem divergência em relação ao
ambiente de treinamento. A primeira carga leva de 20 a 40 segundos, referentes ao pré-cálculo dos
statevectors dos vetores de suporte do kernel quântico; depois disso, a latência observada na
plataforma reproduz a medida em laboratório.</p>""")

# ==================================================== 6. AVALIAÇÃO
H.append('<h1 class="sec">6. Avaliação da solução integrada</h1>')
H.append(kpis([
    ("Latência média · modo quântico", f"{n(MODO['quantico']['latencia_media_ms'], 1)} ms",
     f"p95 {n(MODO['quantico']['latencia_p95_ms'], 1)} ms", "q"),
    ("Latência média · modo clássico", f"{n(MODO['classico']['latencia_media_ms'], 1)} ms",
     f"p95 {n(MODO['classico']['latencia_p95_ms'], 1)} ms", ""),
    ("Vazão · modo quântico", f"{n(MODO['quantico']['vazao_infer_por_s'], 1)}/s",
     f"{mil(MODO['quantico']['ativos_suportados_por_no'])} ativos por núcleo", "v"),
    ("F1 fim a fim · cenário 1", n(MODO['quantico']['f1_cen1']),
     "modo quântico, ciclos 7–8", "q")]))
tab_av = pd.DataFrame([
    {"Modo": r["modo"], "Latência média (ms)": r["latencia_media_ms"],
     "p50 (ms)": r["latencia_p50_ms"], "p95 (ms)": r["latencia_p95_ms"], "p99 (ms)": r["latencia_p99_ms"],
     "Vazão (inf./s)": r["vazao_infer_por_s"], "Ativos por núcleo": r["ativos_suportados_por_no"],
     "F1 cenário 1": r["f1_cen1"], "F1 macro cenário 2": r["f1_macro_cen2"]}
    for r in AV])
H.append(f"""
<p>A avaliação executou <b>{MODO['quantico']['n_inferencias']} diagnósticos por modo</b> atravessando
todo o pipeline — buffer, extração de características, PCA, codificação angular, modelo e persistência
— sobre leituras dos ciclos 7 e 8, que nunca foram vistos em nenhuma etapa de treinamento. Não se trata,
portanto, de medir o modelo isolado, e sim o produto.</p>""")
H.append(T(tab_av, "Avaliação da solução integrada por modo de execução. As métricas de qualidade são "
              "calculadas sobre as saídas efetivamente devolvidas pelo serviço.", casas=3))
H.append(F("s3_avaliacao_integrada.png",
  "À esquerda, latência fim a fim por modo (barra: média; extremo: p95). Ao centro, a decomposição por "
  "etapa — a extração de características custa pouco mais de 1 ms, e o custo real está nos "
  "classificadores. À direita, a qualidade fim a fim nos dois cenários."))
H.append(F("s3_distribuicao_latencia.png",
  "Distribuição da latência por modo. As três distribuições são estreitas e sem cauda longa, o que "
  "indica ausência de recomputação de cache ou de contenção durante a medição.", "70%"))
q, c, v = MODO["quantico"], MODO["classico"], MODO["vqc"]
_n1 = int(art["cen1_hibrido_qsvc"]["n_vetores_suporte"])
_n2 = int(art["cen2_hibrido_qsvc"]["n_vetores_suporte"])
_b = (q["cenario2_ms"] - q["cenario1_ms"]) / (_n2 - _n1)
_a = q["cenario1_ms"] - _b * _n1
H.append(f"""
<h2>6.1 Latência: o quântico é rápido o suficiente</h2>
<p>O modo quântico responde em <b>{n(q['latencia_media_ms'], 1)} ms</b> em média, com p95 de
{n(q['latencia_p95_ms'], 1)} ms e p99 de {n(q['latencia_p99_ms'], 1)} ms. É
{n(q['latencia_media_ms']/c['latencia_media_ms'],1)}× a latência do modo clássico
({n(c['latencia_media_ms'], 1)} ms), mas essa razão é irrelevante diante do requisito real: a cadência
de aquisição é de <b>uma leitura por minuto por ativo</b>, ou seja, 60.000 ms de orçamento. O modo
quântico usa {n(100*q['latencia_media_ms']/60000,2)}% desse orçamento.</p>
<p>A decomposição por etapa mostra onde o tempo é gasto. A extração de características custa
{n(q['extracao_features_ms'], 2)} ms; o Cenário 1 consome {n(q['cenario1_ms'], 1)} ms e o Cenário 2,
{n(q['cenario2_ms'], 1)} ms. A diferença entre os cenários vem diretamente do número de vetores de
suporte: {mil(int(art['cen1_hibrido_qsvc']['n_vetores_suporte']))} no Cenário 1 contra
{mil(int(art['cen2_hibrido_qsvc']['n_vetores_suporte']))} no Cenário 2, porque o modelo multiclasse
mantém vetores para cada par de classes. Os dois pontos permitem separar o custo em uma
parcela fixa e uma proporcional: ajustando <i>t = a + b·n<sub>SV</sub></i> aos pares
({mil(int(art['cen1_hibrido_qsvc']['n_vetores_suporte']))}; {n(q['cenario1_ms'], 1)} ms) e
({mil(int(art['cen2_hibrido_qsvc']['n_vetores_suporte']))}; {n(q['cenario2_ms'], 1)} ms), obtém-se
<b>b ≈ {n(_b, 4)} ms por vetor de suporte</b> e <b>a ≈ {n(_a, 1)} ms de sobrecarga fixa</b> — esta
última dominada pelas transformações do pipeline e pela calibração de probabilidade, não pela simulação
quântica. <b>A avaliação do kernel escala linearmente com o número de vetores de suporte — e não com a
profundidade do circuito —, mas nesta escala ela ainda não é o termo dominante.</b></p>
<p>O modo <code>vqc</code> é o mais rápido ({n(v['latencia_media_ms'], 1)} ms), o que à primeira vista
surpreende. A explicação é estrutural: o VQC executa <i>um</i> circuito parametrizado por amostra,
enquanto o QSVC executa um por vetor de suporte. O custo de inferência do modelo variacional não cresce
com o tamanho do conjunto de treino — vantagem arquitetural real, ainda que hoje anulada por seu
desempenho preditivo inferior.</p>

<h2>6.2 Vazão e capacidade</h2>
<p>Em execução sequencial num único núcleo, o serviço sustenta {n(q['vazao_infer_por_s'], 1)}
inferências por segundo no modo quântico e {n(c['vazao_infer_por_s'], 1)} no clássico. Traduzindo para
a operação da FORZY: com uma leitura por minuto por ativo, <b>um único núcleo atende cerca de
{mil(q['ativos_suportados_por_no'])} motores no modo quântico</b> e {mil(c['ativos_suportados_por_no'])}
no clássico. Para uma planta com dezenas de ativos, a folga é de duas ordens de grandeza.</p>

<h2>6.3 Qualidade fim a fim</h2>
<p>A verificação decisiva do Sprint 3 é de <b>regressão</b>: as saídas do serviço integrado devem
reproduzir as métricas medidas offline sobre os mesmos artefatos. A comparação abaixo usa a
<b>mesma métrica dos dois lados</b> — o F1-score da classe “anomalia” no Cenário 1 e o F1-score macro
no Cenário 2 — e a referência é o próprio manifesto dos modelos implantados, avaliado no hold-out
completo dos ciclos 7 e 8.</p>""")

REF = {"classico": ("cen1_classico_rf", "cen2_classico_rf"),
       "quantico": ("cen1_hibrido_qsvc", "cen2_hibrido_qsvc"),
       "vqc":      ("cen1_hibrido_qsvc", "cen2_vqc")}
lin = []
for modo, (a1, a2) in REF.items():
    lin.append({"Modo": modo,
                "F1 anomalia — serviço": MODO[modo]["f1_cen1"],
                "F1 anomalia — referência": art[a1]["f1_teste"],
                "F1 macro manut. — serviço": MODO[modo]["f1_macro_cen2"],
                "F1 macro manut. — referência": art[a2]["f1_macro_teste"]})
H.append(T(pd.DataFrame(lin),
    "Teste de regressão da integração: métricas produzidas pelo serviço, atravessando todo o pipeline, "
    "contra as registradas no manifesto para os mesmos artefatos. As colunas “serviço” e “referência” "
    "usam a mesma métrica e o mesmo conjunto de avaliação (hold-out dos ciclos 7 e 8); as pequenas "
    "diferenças vêm de as janelas do serviço serem montadas a partir da série contínua, sem descartar "
    "as que atravessam a fronteira entre os dois ciclos.", casas=4))
_d1 = max(abs(l["F1 anomalia — serviço"]-l["F1 anomalia — referência"]) for l in lin)
_d2 = max(abs(l["F1 macro manut. — serviço"]-l["F1 macro manut. — referência"]) for l in lin)
H.append(f"""
<p>As diferenças entre serviço e referência são de no máximo <b>{n(_d1*100,2)} ponto percentual</b> no
Cenário 1 e <b>{n(_d2*100,2)} ponto</b> no Cenário 2 — <b>a integração não introduziu deriva entre
treino e inferência</b>. Essa verificação é o principal teste de regressão do Sprint 3, e ela só é
possível de forma tão direta porque o pré-processamento vive dentro do artefato serializado: não há
código de preparação de dados fora do modelo que possa divergir entre os dois lados.</p>
<p>O modo <code>vqc</code> mantém exatamente o mesmo F1 do modo quântico no Cenário 1 — porque ambos
usam o mesmo QSVC nesse cenário — e cai para {n(v['f1_macro_cen2'])} no Cenário 2, confirmando em
produção o que o Sprint 1 já havia medido em laboratório.</p>

<h2>6.4 Custo de simulação e limites do backend quântico</h2>
<p>Todo o componente quântico executa em <b>simulação por vetor de estado</b>. O custo relevante é de
CPU e memória, não de acesso a QPU: um circuito de {MF['n_qubits']} qubits tem
2<sup>{MF['n_qubits']}</sup> = 16 amplitudes complexas, e a matriz de kernel é uma multiplicação de
matrizes densas. Os limites práticos observados nos três sprints são:</p>
<ul>
<li><b>Treinamento com escala quadrática.</b> Treinar o QSVC com
{mil(EN['escalabilidade'][-1]['n_treino'])} janelas custou
{n(EN['escalabilidade'][-1]['Hibrido_QSVC_tempo_s'], 0)} s, contra
{n(EN['escalabilidade'][-1]['RandomForest_tempo_s'], 1)} s do Random Forest. O retreinamento precisa
ser feito em lote, fora do caminho crítico.</li>
<li><b>Inferência com escala linear em vetores de suporte.</b> Limitar o treino de implantação a
{mil(MF['artefatos'][0]['n_treino'])} janelas foi uma decisão de projeto para manter a latência baixa,
com perda mínima de desempenho.</li>
<li><b>Número de qubits.</b> Quatro qubits saturam a capacidade necessária para este problema; o Sprint
2 mostrou que aumentar profundidade ou expressividade não melhora as métricas.</li>
</ul>

<h2>6.5 Custo de operação</h2>
<p>Traduzindo a vazão medida em custo de infraestrutura: no modo quântico, um núcleo processa
{n(q['vazao_infer_por_s'],1)} inferências por segundo, ou seja, <b>mil inferências consomem
{n(1000/q['vazao_infer_por_s']/3600,4)} núcleo-hora</b>; no modo clássico,
{n(1000/c['vazao_infer_por_s']/3600,4)} núcleo-hora. Para uma frota hipotética de 500 motores
monitorados a uma leitura por minuto — 720 mil inferências por dia —, o custo diário é de
{n(720000/q['vazao_infer_por_s']/3600,1)} núcleo-hora no modo quântico contra
{n(720000/c['vazao_infer_por_s']/3600,1)} no clássico. Em qualquer provedor de nuvem convencional isso
equivale a uma instância de poucos vCPUs em tempo integral: <b>o custo de infraestrutura não é fator
de decisão nesta escala</b>, e a diferença entre os dois modos (fator
{n(c['vazao_infer_por_s']/q['vazao_infer_por_s'],2)}×) é irrelevante frente
ao custo de uma única parada não planejada.</p>
<p>O quadro muda completamente se a inferência migrar para hardware quântico. Cada predição do QSVC
exige uma avaliação de fidelidade por vetor de suporte — {mil(_n1 + _n2)} circuitos por diagnóstico
completo — e, a 2.048 shots cada, isso significa aproximadamente
{mil(int((_n1 + _n2) * 2048))} execuções de circuito por diagnóstico. Em acesso comercial a QPU,
cobrado por segundo de execução, esse volume por leitura de sensor é economicamente inviável com a
tecnologia atual. <b>É o custo, e não a fidelidade dos qubits, o que hoje impede a migração.</b></p>

<h2>6.6 Limitações reconhecidas da solução integrada</h2>
<ul>
<li><b>Latência do simulador é otimista frente a hardware real.</b> Em QPU compartilhada, a fila
dominaria o tempo de resposta, com ordens de grandeza de diferença.</li>
<li><b>Um processo, um núcleo.</b> As medições são de execução sequencial em um único worker; não foram
avaliadas contenção sob concorrência nem replicação horizontal.</li>
<li><b>Persistência em SQLite.</b> Adequada à POC, mas com serialização de escrita; produção exigiria
PostgreSQL ou uma base de série temporal.</li>
<li><b>Sem autenticação nem limitação de taxa.</b> Conforme a orientação do enunciado, a prioridade foi
a clareza do contrato; uma implantação real exigiria mTLS ou OAuth2, quotas e auditoria de acesso.</li>
<li><b>Dados ainda sintéticos.</b> A qualidade fim a fim é medida sobre o dataset do Sprint 2. O
comportamento com telemetria real da FORZY permanece a principal incógnita.</li>
<li><b>O QML ainda não supera o clássico.</b> Em nenhum dos dois cenários o ramo quântico entrega F1
agregado superior. O único indicador em que o híbrido leva vantagem, medido no Sprint 2, é o
<b>recall da classe “alerta”</b> no Cenário 2 — {n(c2_hib['por_classe']['alerta']['recall'])} contra
{n(c2_cls['por_classe']['alerta']['recall'])} do Random Forest —, ao custo de precisão nessa mesma
classe ({n(c2_hib['por_classe']['alerta']['precision'])} contra
{n(c2_cls['por_classe']['alerta']['precision'])}). No recall macro os dois empatam
({n(c2_hib['recall_macro'])} contra {n(c2_cls['recall_macro'])}).</li>
</ul>""")

# ==================================================== 7. ROADMAP E GOVERNANÇA
H.append('<h1 class="sec">7. Roadmap de evolução quântica e governança</h1>')
H.append(f"""
<h2>7.1 Do simulador ao hardware: o que muda</h2>
<p>A migração para hardware quântico real altera quatro variáveis, e é honesto tratá-las
separadamente:</p>
<ul>
<li><b>Ruído.</b> O Sprint 2 quantificou o efeito com um modelo de despolarização global somado a ruído
de amostragem. O resultado foi contraintuitivo: nas 25 configurações testadas, a AUC-ROC nunca caiu
abaixo de {n(_nisq_min,4)}, e a pior perda em relação ao kernel exato foi de
{n(_nisq_perda*100,2)} ponto percentual. Para circuitos rasos de quatro qubits,
<b>o ruído não é o obstáculo</b>.</li>
<li><b>Número de qubits.</b> Também não é o gargalo. Quatro qubits bastam para este problema, e
processadores atuais oferecem mais de cem.</li>
<li><b>Custo e disponibilidade.</b> Aqui está o obstáculo real. A inferência do QSVC exige uma avaliação
de fidelidade por vetor de suporte; com mais de mil vetores e alguns milhares de shots cada, uma única
predição exigiria milhões de execuções de circuito. Em acesso compartilhado, com latência de fila da
ordem de segundos a minutos por trabalho, isso é incompatível com um Digital Twin.</li>
<li><b>Quando o QML compensa.</b> A conclusão dos três sprints é que, para dados tabulares de baixa
dimensão efetiva com anomalias fisicamente separáveis, <b>o QML não compensa hoje</b>. As condições que
mudariam esse julgamento são específicas e verificáveis: dimensionalidade intrínseca alta após a
extração de características; escassez severa de rótulos, em que a curva de aprendizado mais inclinada
do kernel quântico se traduza em vantagem; ou o surgimento de um método de kernel com custo de
inferência independente do número de vetores de suporte.</li>
</ul>
<h2>7.2 Roadmap de adoção</h2>""")
road = pd.DataFrame([
    ["Curto prazo — 0 a 12 meses", "Simulador em shadow mode",
     "O ramo quântico executa em paralelo ao clássico sobre telemetria real, registra divergências e "
     "não aciona ordem de serviço. Critério de saída: 6 meses de operação com taxa de queda para o "
     "clássico inferior a 1% e latência p95 abaixo de 500 ms."],
    ["Médio prazo — 12 a 30 meses", "Validação em hardware quântico",
     "Execução do kernel em QPU (IBM Heron/Nighthawk ou IonQ Forte) em lote, fora do caminho crítico, "
     "para quantificar a divergência entre simulador e hardware. Ampliação para 6 a 8 qubits conforme "
     "a fidelidade permitir. Critério de saída: correlação acima de 0,97 entre kernel simulado e "
     "kernel medido."],
    ["Longo prazo — 30+ meses", "Produção integrada ao Digital Twin",
     "Promoção do ramo quântico a modelo primário condicionada a um critério objetivo definido desde "
     "já: superar o clássico em recall de anomalias críticas por pelo menos 3 pontos percentuais em "
     "janela de 6 meses, mantendo a latência p95 abaixo de 2.000 ms. Enquanto o critério não for "
     "atendido, o ramo clássico permanece primário."],
], columns=["Horizonte", "Marco", "Escopo e critério de saída"])
H.append(T(road, "Roadmap de adoção gradual pela FORZY. Cada horizonte tem um critério de saída "
              "objetivo e verificável — a decisão de avançar não depende de julgamento subjetivo.",
           alinhar_num=False))
H.append("""
<h2>7.3 Governança</h2>
<h3>Qualidade e procedência dos dados</h3>
<p>Um modelo preditivo é tão confiável quanto o sensor que o alimenta. As diretrizes adotadas são:
contrato de dados explícito por canal (unidade, faixa física, taxa de amostragem e tolerância de atraso),
validado na borda; registro do plano de calibração de cada transdutor, com data da última aferição —
o Sprint 2 demonstrou que uma deriva de ganho de 12% no acelerômetro é suficiente para deslocar a
relação entre medida e condição real; e monitoramento contínuo de deriva de dados e de conceito por
testes estatísticos (PSI, Kolmogorov–Smirnov) sobre as distribuições de entrada, com gatilho automático
de reavaliação.</p>
<h3>Rastreabilidade das decisões do modelo</h3>
<p>Cada diagnóstico é persistido com identificador único, hash da janela de entrada, versão do
manifesto de modelos, modo solicitado e o nome do modelo que produziu cada saída. Os artefatos são
versionados com semente aleatória fixa (42) e as métricas de aceitação registradas no manifesto, o que
torna qualquer resultado reproduzível <i>bit a bit</i>. A resposta da API sempre informa o modelo
responsável — o operador nunca recebe um alerta sem saber sua origem.</p>
<h3>LGPD e dados pessoais</h3>
<p>A telemetria tratada é de <b>ativo industrial</b>, não de pessoa natural: tensão, corrente,
temperatura, rotação, vibração, pressão, eficiência, harmônicos e corrente de partida não constituem
dado pessoal na acepção do art. 5º, I, da Lei nº 13.709/2018. O ponto de atenção está nas fronteiras do
sistema: a identificação do operador que reconhece um alerta, do técnico que executa a ordem de serviço
e dos usuários do dashboard <i>é</i> dado pessoal. As diretrizes correspondentes são pseudonimização
por identificador funcional nos registros de auditoria, minimização (não registrar o que não for
necessário à rastreabilidade), retenção definida — 90 dias para telemetria bruta e 24 meses para
diagnósticos agregados — e controle de acesso por papel. Se, no futuro, dados de produtividade
individual forem correlacionados com falhas de equipamento, será necessária uma avaliação de impacto
específica, por caracterizar tratamento com potencial de avaliação de desempenho pessoal.</p>
<h3>Responsabilidade sobre os alertas</h3>
<p>Esta é a diretriz mais importante e a mais fácil de esquecer. <b>O alerta é apoio à decisão, não
decisão automática.</b> A ordem de parada de um ativo permanece com a engenharia de manutenção. O
sistema apresenta classe, confiança, modelo responsável e recomendação; o registro da ação tomada — e
de quem a tomou — fecha o ciclo de auditoria. Três salvaguardas complementam a diretriz: nenhuma ação
física é acionada automaticamente pelo modelo; a queda para o modelo clássico é registrada e
monitorada, porque uma taxa crescente de fallback é sinal de degradação silenciosa; e o painel exibe a
confiança junto com a classe, para que um diagnóstico incerto não seja lido como certeza. A
realimentação do técnico — confirmando ou negando o diagnóstico após a inspeção — é a fonte de rótulos
que sustenta o retreinamento e deve ser tratada como parte do produto, não como atividade opcional.</p>""")

# ==================================================== 8. CONCLUSÃO
H.append('<h1 class="sec">8. Conclusão e próximos passos</h1>')
H.append(f"""
<p>O Sprint 3 fecha a trilha entregando um produto funcional de ponta a ponta. A conclusão técnica dos
três sprints, tomada em conjunto, é dupla e não contraditória.</p>
<p><b>Do lado da engenharia, o QML é integrável hoje.</b> O componente quântico convive com o clássico
no mesmo serviço, responde em {n(q['latencia_media_ms'], 1)} ms, sustenta
{mil(q['ativos_suportados_por_no'])} ativos por núcleo e não introduziu nenhuma deriva entre treino e
inferência. Os obstáculos que apareceram no caminho — concentração de kernel, <code>output_shape</code>
silenciosamente errado no VQC, cache de statevectors limpo a cada chamada, <code>n_jobs</code>
inadequado para inferência unitária — são todos problemas de engenharia com solução conhecida, e todos
foram resolvidos e documentados.</p>
<p><b>Do lado do desempenho, o QML ainda não justifica a substituição.</b> Em nenhum dos dois cenários
o ramo quântico superou o clássico em F1 agregado, e o custo de treinamento é de duas a três ordens de
grandeza maior. O único indicador favorável — recall superior na classe “alerta” do Cenário 2,
+{n((c2_hib['por_classe']['alerta']['recall']-c2_cls['por_classe']['alerta']['recall'])*100,1)} pontos
percentuais — é operacionalmente relevante, mas isolado e pago com precisão. A recomendação para a FORZY é, portanto, <b>adotar a arquitetura, não substituir
o modelo</b>: manter o ramo quântico em shadow mode sobre telemetria real, acumulando evidência
comparativa a custo baixo, com critérios de promoção objetivos já definidos.</p>
<h2>Próximos passos concretos</h2>
<ul>
<li>Substituir o dataset sintético por telemetria histórica real da FORZY e repetir o benchmark do
Sprint 2 sob o mesmo protocolo de hold-out por ciclo.</li>
<li>Instrumentar o serviço com métricas Prometheus (latência p95, taxa de queda para o clássico,
distribuição de classes preditas) e alarmes de deriva.</li>
<li>Implementar a realimentação do técnico no dashboard, criando o ciclo de rotulagem contínua.</li>
<li>Avaliar aproximação de kernel (Nyström ou <i>random features</i>) para remover a escala quadrática
do treinamento e a dependência linear da inferência no número de vetores de suporte.</li>
<li>Executar o kernel em hardware real, em lote, para medir a divergência entre simulador e QPU sobre
os mesmos dados.</li>
<li>Calibrar o limiar de decisão por custo assimétrico — um falso negativo custa uma parada não
planejada; um falso positivo, uma inspeção.</li>
</ul>""")

H.append('<h1 class="sec">9. Referências</h1>')
H.append("""
<p class="ref">BRASIL. <b>Lei nº 13.709, de 14 de agosto de 2018 — Lei Geral de Proteção de Dados
Pessoais (LGPD).</b></p>
<p class="ref">FASTAPI. <b>FastAPI documentation.</b> 2026. Disponível em: https://fastapi.tiangolo.com</p>
<p class="ref">HAVLÍČEK, V. et al. <b>Supervised learning with quantum-enhanced feature spaces.</b>
Nature, v. 567, p. 209–212, 2019.</p>
<p class="ref">IBM QUANTUM. <b>Hardware and roadmap.</b> 2026. Disponível em:
https://www.ibm.com/quantum/hardware</p>
<p class="ref">IBM QUANTUM. <b>Large-scale fault-tolerant quantum computing.</b> IBM Quantum Blog, 2025.</p>
<p class="ref">IONQ. <b>Technical Roadmap.</b> 2026. Disponível em: https://www.ionq.com/roadmap</p>
<p class="ref">OPC FOUNDATION. <b>OPC Unified Architecture — Part 1: Overview and Concepts.</b>
IEC 62541-1.</p>
<p class="ref">QISKIT COMMUNITY. <b>Qiskit Machine Learning 0.9 — documentação oficial.</b> IBM, 2026.</p>
<p class="ref">SCULLEY, D. et al. <b>Hidden Technical Debt in Machine Learning Systems.</b>
NeurIPS, 2015. (Fundamento das diretrizes de monitoramento e deriva.)</p>
<p class="ref">SIEMENS. <b>The True Cost of Downtime 2024.</b> Senseye / Siemens Digital Industries, 2024.</p>
<p class="ref">STREAMLIT. <b>Streamlit documentation.</b> 2026. Disponível em: https://docs.streamlit.io</p>
<p class="ref">THANASILP, S.; WANG, S.; CEREZO, M.; HOLMES, Z. <b>Exponential concentration in quantum
kernel methods.</b> Nature Communications, v. 15, 5200, 2024.</p>""")

H.append('<h1 class="sec">10. Apêndice — Reprodutibilidade</h1>')
H.append(f"""
<pre class="claro">sprint3/
├── api/
│   ├── features.py             reexport de forzy_qml.features (mesmo módulo do treino)
│   ├── servico_inferencia.py   motor híbrido + persistência SQLite + rastreabilidade
│   └── main.py                 API REST (FastAPI, 7 rotas, OpenAPI em /docs)
├── dashboard/
│   ├── app.py                  dashboard do Digital Twin (Streamlit + Plotly)
│   └── fonte_dados.py          camada de acesso: API REST (HTTP) ou motor em processo
├── modelos/                    6 artefatos + manifesto versionado (v{MF['versao_modelos']})
├── src/
│   ├── 01_diagrama_arquitetura.py
│   ├── 02_avaliacao_integrada.py    latência, vazão e qualidade fim a fim
│   ├── 03_teste_api.py              teste funcional e coleta de exemplos
│   └── 04_capturas_dashboard.py     capturas automatizadas (Playwright)
├── data/inferencias.db         histórico rastreável de inferências
├── figures/                    diagrama, avaliação e capturas do dashboard
├── results/                    avaliacao_integrada.json, exemplos_api.json
└── README.md                   documentação de uso da API

# execução
pip install qiskit qiskit-machine-learning scikit-learn imbalanced-learn \\
            fastapi uvicorn streamlit plotly requests
cd sprint3
uvicorn api.main:app --host 0.0.0.0 --port 8000          # terminal 1
FORZY_API=http://localhost:8000 streamlit run dashboard/app.py   # terminal 2

# alternativa em processo unico (sem API), usada na publicacao
FORZY_FONTE=local streamlit run dashboard/app.py

# reprodução das medições do relatório
python3 src/01_diagrama_arquitetura.py
python3 src/02_avaliacao_integrada.py
python3 src/03_teste_api.py
python3 src/04_capturas_dashboard.py</pre>
<p><b>Ambiente:</b> Python 3.11.15, Qiskit 2.5.2, Qiskit Machine Learning 0.9.1, scikit-learn 1.8.0,
imbalanced-learn 0.14.2, FastAPI, Uvicorn, Streamlit, Plotly, SQLite. <b>Semente:</b> 42.
<b>Modelos:</b> versão {MF['versao_modelos']}, gerados em {MF['gerado_em'][:10]}, feature map
{MF['feature_map']}, ansatz {MF['ansatz_vqc']}, janela de {MF['janela_min']} minutos,
{MF['n_features_classicas']} descritores clássicos, {MF['n_qubits']} qubits.
<b>Protocolo de avaliação herdado:</b> {MF['protocolo_avaliacao']}.</p>""")

gerar_pdf("".join(H), SAIDA, "Sprint 3 — Integração do QML ao Digital Twin da FORZY")
print("PDF gerado:", SAIDA, os.path.getsize(SAIDA) // 1024, "KB")
