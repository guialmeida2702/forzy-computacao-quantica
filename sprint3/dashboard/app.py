# -*- coding: utf-8 -*-
"""
FORZY / Sprint 3 - Dashboard do Digital Twin.

Consome o servico de inferencia (API REST FastAPI ou motor em processo,
conforme a variavel de ambiente FORZY_FONTE) e apresenta o estado do motor
industrial em tempo quase real: indicadores dos sensores, deteccao de anomalia, risco de
manutencao, recomendacao de acao e historico rastreavel das inferencias.

Executar:  streamlit run dashboard/app.py
"""
import os, sys, time, json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fonte_dados as fonte

ORIGEM = fonte.descricao_origem()
SENSORES = ["tensao_V","corrente_A","temperatura_C","rotacao_RPM","vibracao_mm_s",
            "pressao_bar","eficiencia_pct","thd_tensao_pct","corrente_partida_A"]
ROTULOS = {"tensao_V":"Tensão (V)","corrente_A":"Corrente (A)","temperatura_C":"Temperatura (°C)",
           "rotacao_RPM":"Rotação (RPM)","vibracao_mm_s":"Vibração (mm/s)","pressao_bar":"Pressão (bar)",
           "eficiencia_pct":"Eficiência (%)","thd_tensao_pct":"THD de tensão (%)",
           "corrente_partida_A":"Corrente de partida (A)"}
NOME_CLASSE = {"normal":"NORMAL","alerta":"ALERTA","critico":"CRÍTICO"}
def num(v, k=2):
    return f"{v:.{k}f}".replace(".", ",")
FAIXA_OK = {"tensao_V":(210,230),"corrente_A":(0,22),"temperatura_C":(0,75),
            "rotacao_RPM":(1740,1800),"vibracao_mm_s":(0,2.8),"pressao_bar":(5.5,6.5),
            "eficiencia_pct":(88,100),"thd_tensao_pct":(0,3.5),"corrente_partida_A":(0,150)}
COR_CLASSE = {"normal":"#2E7D32","alerta":"#F9A825","critico":"#C62828"}

st.set_page_config(page_title="FORZY | Digital Twin - Motor 220 V",
                   page_icon=":electric_plug:", layout="wide")

st.markdown("""
<style>
.block-container{padding-top:1.6rem;padding-bottom:1rem;}
.cartao{border-radius:10px;padding:14px 16px;color:#fff;}
.rotulo{font-size:0.78rem;opacity:.85;text-transform:uppercase;letter-spacing:.05em;}
.valor{font-size:1.55rem;font-weight:700;line-height:1.25;}
.sub{font-size:0.78rem;opacity:.9;}
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer {display:none !important;}
</style>""", unsafe_allow_html=True)


@st.cache_data(ttl=30)
def saude():
    return fonte.saude()


@st.cache_data(ttl=600)
def manifesto():
    return fonte.manifesto()


def buscar_leituras(inicio, n):
    return fonte.buscar_leituras(inicio, n)


def predizer(leituras, motor_id, modo):
    return fonte.predizer(leituras, motor_id, modo)


def historico(motor_id, limite=60):
    return fonte.historico(motor_id, limite)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("FORZY Digital Twin")
st.sidebar.caption("Computação Quântica e IA — Sprint 3")
h = saude()
if h.get("status") == "ok":
    st.sidebar.success(f"Serviço de inferência online — modelos v{h.get('versao_modelos','?')}")
    st.sidebar.caption(f"Origem dos diagnósticos: {ORIGEM}")
else:
    st.sidebar.error(f"Serviço de inferência indisponível: {h.get('detalhe','')}")
    st.stop()

# parametros de URL permitem abrir o painel num instante especifico do ativo
_q = st.query_params
motor_id = st.sidebar.selectbox("Ativo monitorado", ["MOTOR-220V-01", "MOTOR-220V-02"])
MODOS = ["quantico", "classico", "vqc", "auto"]
_modo_url = _q.get("modo", "quantico")
_NOME_MODO = {"quantico": "quântico (QSVC híbrido)", "classico": "clássico (Random Forest)",
              "vqc": "quântico variacional (VQC)", "auto": "automático (com queda para o clássico)"}
modo = st.sidebar.radio("Motor de inferência", MODOS,
                        format_func=lambda m: _NOME_MODO[m],
                        index=MODOS.index(_modo_url) if _modo_url in MODOS else 0,
                        help="quantico = QSVC híbrido (simulador Qiskit); "
                             "vqc = classificador variacional; auto = quântico com queda para o clássico")
JANELA = 15
total = buscar_leituras(0, 1)["total"]
try:
    _pos_url = int(_q.get("pos", 2470))
except (TypeError, ValueError):
    _pos_url = 2470
pos = st.sidebar.slider("Instante da operação (minuto)", JANELA, total - 1,
                        value=min(max(_pos_url, JANELA), total - 1), step=1,
                        help="Reproduz a série real de sensores do dataset validado no Sprint 2")
avanco = st.sidebar.checkbox("Avanço automático (streaming)", value=False)
janela_grafico = st.sidebar.slider("Histórico exibido (min)", 30, 300, 120, 10)
st.sidebar.markdown("---")
mf = manifesto()
if mf:
    st.sidebar.markdown(
        f"**Modelos em produção**\n\n"
        f"- Versão: `{mf.get('versao_modelos')}`\n"
        f"- Feature map: `{mf.get('feature_map')}`\n"
        f"- Qubits: `{mf.get('n_qubits')}`\n"
        f"- Ansatz VQC: `{mf.get('ansatz_vqc')}`\n"
        f"- Janela: `{mf.get('janela_min')} min`")

# ------------------------------------------------------------------ dados
bloco = buscar_leituras(max(pos - janela_grafico + 1, 0), min(janela_grafico, pos + 1))
serie = pd.DataFrame(bloco["leituras"])
ref = pd.DataFrame(bloco["referencia"])
leituras_janela = serie.tail(JANELA).to_dict(orient="records")
t0 = time.time()
diag = predizer(leituras_janela, motor_id, modo)
lat_total = (time.time() - t0) * 1000

anom = diag["deteccao_anomalia"]; man = diag["predicao_manutencao"]
cor_estado = COR_CLASSE[man["classe"]]

# ------------------------------------------------------------------ cabecalho
st.markdown(f"### Gêmeo digital do ativo `{motor_id}` &nbsp;|&nbsp; motor de indução trifásico 220 V / 7,5 kW")
c = st.columns([1.15, 1.15, 1.15, 1.15, 1.4])
cartoes = [
    ("Estado do ativo", NOME_CLASSE.get(man["classe"], man["classe"].upper()),
     f"confiança {num(man['confianca']*100,1)}%", cor_estado),
    ("Detecção de anomalia", anom["classe"].upper(),
     f"P(anomalia) = {num(anom['probabilidade_anomalia']*100,1)}%",
     "#C62828" if anom["codigo"] == 1 else "#2E7D32"),
    ("Risco de falha", f"{num(man['risco_falha_pct'],1)}%", "janela de 15 min", "#455A64"),
    ("Latência da inferência", f"{diag['latencia_ms']['total']:.0f} ms",
     f"ida e volta {lat_total:.0f} ms", "#37474F"),
]
for col, (rot, val, sub, cor) in zip(c[:4], cartoes):
    col.markdown(f"<div class='cartao' style='background:{cor}'>"
                 f"<div class='rotulo'>{rot}</div><div class='valor'>{val}</div>"
                 f"<div class='sub'>{sub}</div></div>", unsafe_allow_html=True)
c[4].markdown(f"<div class='cartao' style='background:#1A237E'>"
              f"<div class='rotulo'>Modelos utilizados</div>"
              f"<div class='sub' style='font-size:.82rem;margin-top:4px'>"
              f"Cen.1: {anom['modelo']}<br>Cen.2: {man['modelo']}</div></div>",
              unsafe_allow_html=True)

st.markdown("")
if man["classe"] == "critico":
    st.error(f"**Ação recomendada** — {diag['recomendacao']}")
elif man["classe"] == "alerta" or anom["codigo"] == 1:
    st.warning(f"**Ação recomendada** — {diag['recomendacao']}")
else:
    st.success(f"**Ação recomendada** — {diag['recomendacao']}")

# ------------------------------------------------------------------ indicadores
esq, dir_ = st.columns([2.05, 1])
with esq:
    st.markdown("#### Indicadores dos sensores (leitura mais recente)")
    atual = serie.iloc[-1]
    ant = serie.iloc[-2] if len(serie) > 1 else atual
    linhas = [SENSORES[:5], SENSORES[5:]]
    for grupo in linhas:
        cols = st.columns(len(grupo))
        for col, s in zip(cols, grupo):
            lo, hi = FAIXA_OK[s]
            fora = not (lo <= atual[s] <= hi)
            col.metric(ROTULOS[s], num(atual[s]), f"{atual[s]-ant[s]:+.2f}".replace(".", ","),
                       delta_color="inverse" if fora else "normal")
            col.caption(("fora da faixa " if fora else "faixa nominal ") +
                       f"[{str(lo).replace('.', ',')} – {str(hi).replace('.', ',')}]")

    st.markdown("#### Evolução temporal")
    escolhidos = st.multiselect("Sensores exibidos", SENSORES,
                                default=["temperatura_C", "vibracao_mm_s", "corrente_A"],
                                format_func=lambda s: ROTULOS[s],
                                label_visibility="collapsed")
    if escolhidos:
        fig = go.Figure()
        eixo = np.arange(len(serie)) - len(serie) + 1
        for s in escolhidos:
            fig.add_trace(go.Scatter(x=eixo, y=serie[s], name=ROTULOS[s], mode="lines"))
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10),
                          xaxis_title="minutos em relação ao instante atual",
                          separators=",.", legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, use_container_width=True)

with dir_:
    st.markdown("#### Risco de falha")
    g = go.Figure(go.Indicator(
        mode="gauge+number", value=man["risco_falha_pct"],
        number={"suffix": "%", "valueformat": ".1f"},
        gauge={"axis": {"range": [0, 100]},
               "bar": {"color": cor_estado},
               "steps": [{"range": [0, 25], "color": "#E8F5E9"},
                         {"range": [25, 60], "color": "#FFF8E1"},
                         {"range": [60, 100], "color": "#FFEBEE"}],
               "threshold": {"line": {"color": "#B71C1C", "width": 3}, "value": 60}}))
    g.update_layout(height=230, margin=dict(l=18, r=18, t=10, b=8), separators=",.")
    st.plotly_chart(g, use_container_width=True)

    st.markdown("#### Probabilidades — urgência de manutenção")
    probs = man["probabilidades"]
    ordem = [c for c in ["normal", "alerta", "critico"] if c in probs]
    b = go.Figure(go.Bar(x=[probs[c]*100 for c in ordem],
                         y=[NOME_CLASSE[c].lower() for c in ordem], orientation="h",
                         marker_color=[COR_CLASSE[c] for c in ordem],
                         text=[f"{num(probs[c]*100,1)}%" for c in ordem], textposition="auto"))
    b.update_layout(height=200, margin=dict(l=10, r=10, t=6, b=6), separators=",.",
                    xaxis_title="probabilidade (%)", xaxis_range=[0, 100])
    st.plotly_chart(b, use_container_width=True)

    if not ref.empty:
        r = ref.iloc[-1]
        st.caption(f"Referência do dataset (verdade de referência): regime **{r['regime']}**, "
                   f"anomalia **{int(r['label_anomalia'])}**, classe "
                   f"**{NOME_CLASSE.get(r['classe_manutencao'], r['classe_manutencao']).lower()}**")

# ------------------------------------------------------------------ historico
st.markdown("#### Histórico de inferências (rastreabilidade)")
hist = historico(motor_id, 60)
if hist:
    dh = pd.DataFrame(hist)[["momento","modo_solicitado","modelo_cen1","modelo_cen2",
                             "anomalia","classe_manutencao","risco_falha_pct",
                             "latencia_ms","versao_modelos","id","hash_entrada"]].copy()
    dh["momento"] = dh["momento"].str.replace("T", " ", regex=False)
    dh["modo_solicitado"] = dh["modo_solicitado"].map(lambda m: _NOME_MODO.get(m, m).split(" (")[0])
    dh["classe_manutencao"] = dh["classe_manutencao"].map(lambda c: NOME_CLASSE.get(c, c).lower())
    dh["anomalia"] = dh["anomalia"].map({0: "não", 1: "sim"})
    dh["risco_falha_pct"] = dh["risco_falha_pct"].map(lambda v: num(v, 1))
    dh["latencia_ms"] = dh["latencia_ms"].map(lambda v: num(v, 1))
    dh = dh.rename(columns={"momento":"instante","modo_solicitado":"modo",
                            "modelo_cen1":"modelo cenário 1","modelo_cen2":"modelo cenário 2",
                            "anomalia":"anomalia","classe_manutencao":"urgência",
                            "risco_falha_pct":"risco (%)","latencia_ms":"latência (ms)",
                            "versao_modelos":"versão","id":"id da inferência",
                            "hash_entrada":"hash da entrada"})
    st.dataframe(dh.head(25), use_container_width=True, height=260)
    fig2 = go.Figure()
    dhr = pd.DataFrame(hist).iloc[::-1]
    fig2.add_trace(go.Scatter(y=dhr["risco_falha_pct"], mode="lines+markers", name="risco de falha (%)"))
    fig2.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=10), separators=",.",
                       yaxis_title="risco (%)", xaxis_title="inferências (ordem cronológica)")
    st.plotly_chart(fig2, use_container_width=True)
else:
    st.info("Nenhuma inferência registrada ainda para este ativo.")

with st.expander("Resposta completa do serviço de inferência (JSON)"):
    st.json(diag)

st.caption(f"FORZY Digital Twin — Sprint 3 | {ORIGEM} | inferência "
           f"{diag['id_inferencia']} | modelos v{diag['versao_modelos']}")

if avanco:
    time.sleep(3); st.rerun()
