# -*- coding: utf-8 -*-
"""
FORZY / Sprint 4 - Figuras consolidadas da Documentação Final.

O Sprint 4 não produz novos desenvolvimentos: estas figuras apenas consolidam,
em uma leitura única, números JÁ MEDIDOS nos Sprints 1, 2 e 3 e lidos aqui dos
respectivos arquivos de resultados. Nenhum valor é digitado neste arquivo.

Saídas em sprint4/figures/:
  s4_consolidado_cenarios.png  comparação clássico x híbrido x quântico puro,
                               em pequenos múltiplos (um painel por cenário),
                               agrupada por sprint. A comparação é válida DENTRO
                               de cada sprint: os protocolos de avaliação mudam
                               entre eles e estão declarados no eixo.
  s4_replica_publicada.png     captura da réplica estática publicada.

Saída em sprint4/results/consolidado.json: a tabela que alimenta o relatório.
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S1, S2, S3, S4 = (os.path.join(BASE, f"sprint{i}") for i in (1, 2, 3, 4))
FIG = os.path.join(S4, "figures"); RES = os.path.join(S4, "results")
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)

R1 = json.load(open(os.path.join(S1, "results", "resultados_sprint1.json"), encoding="utf-8"))
BM = json.load(open(os.path.join(S2, "results", "resultados_benchmark_sprint2.json"), encoding="utf-8"))
AV = json.load(open(os.path.join(S3, "results", "avaliacao_integrada.json"), encoding="utf-8"))

# --------------------------------------------------------------------------
# Paleta: mantém o azul e o carmim já usados nas figuras dos Sprints 1-3 e
# substitui o verde por um verde-azulado. O par verde/carmim original não
# separava sob deuteranopia (ΔE 3,9 em OKLab x100); o par adotado separa em
# 11,1 e passa também nos demais testes (banda de luminosidade, croma,
# visão normal e contraste sobre fundo branco).
# --------------------------------------------------------------------------
COR = {"classico": "#2A6EBB", "hibrido": "#00A88A", "quantico": "#C2185B"}
TINTA = "#1D2733"; TINTA2 = "#5B6875"; GRADE = "#E1E7EE"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.edgecolor": GRADE, "axes.labelcolor": TINTA2, "text.color": TINTA,
    "xtick.color": TINTA2, "ytick.color": TINTA2,
    "axes.spines.top": False, "axes.spines.right": False,
})


def bus(lst, nome, campo="modelo"):
    for r in lst:
        if r[campo] == nome:
            return r
    raise KeyError(nome)


MODO = {r["modo"]: r for r in AV}

# --------------------------------------------------------------------------
# Tabela consolidada: para cada sprint e cenário, o melhor clássico, o híbrido
# (etapa clássica -> classificador quântico) e o quântico puro/variacional.
# --------------------------------------------------------------------------
c1_s2_cls = bus(BM["cenario1"], "SVM-RBF (clássico)")
c1_s2_hib = bus(BM["cenario1"], "Híbrido: features clássicas + QSVC")
c1_s2_qp  = bus(BM["cenario1"], "Quântico puro: leitura instantânea + QSVC")
c2_s2_cls = bus(BM["cenario2"], "Random Forest (clássico)")
c2_s2_hib = bus(BM["cenario2"], "Híbrido: features clássicas + QSVC")
c2_s2_qp  = bus(BM["cenario2"], "Quântico puro: leitura instantânea + QSVC")

CONSOLIDADO = {
  "cenario1": {
    "metrica": "F1 da classe anomalia",
    "grupos": [
      {"sprint": "Sprint 1",
       "protocolo": "5 sensores · 200 amostras de treino · partição aleatória",
       "classico": {"modelo": R1["cenario1"]["classico"]["modelo"], "valor": R1["cenario1"]["classico"]["f1"]},
       "hibrido": None,
       "quantico": {"modelo": R1["cenario1"]["quantico"]["modelo"], "valor": R1["cenario1"]["quantico"]["f1"]}},
      {"sprint": "Sprint 2",
       "protocolo": "9 sensores · 1.000 amostras pareadas · hold-out por ciclo",
       "classico": {"modelo": c1_s2_cls["modelo"], "valor": c1_s2_cls["f1"]},
       "hibrido": {"modelo": c1_s2_hib["modelo"], "valor": c1_s2_hib["f1"]},
       "quantico": {"modelo": c1_s2_qp["modelo"], "valor": c1_s2_qp["f1"]}},
      {"sprint": "Sprint 3",
       "protocolo": "serviço integrado · 2.500 inferências · hold-out por ciclo",
       "classico": {"modelo": MODO["classico"]["modelo_cen1"], "valor": MODO["classico"]["f1_cen1"]},
       "hibrido": {"modelo": MODO["quantico"]["modelo_cen1"], "valor": MODO["quantico"]["f1_cen1"]},
       "quantico": None},
    ]},
  "cenario2": {
    "metrica": "F1 macro das três classes",
    "grupos": [
      {"sprint": "Sprint 1",
       "protocolo": "5 sensores · 200 amostras de treino · partição aleatória",
       "classico": {"modelo": R1["cenario2"]["classico"]["modelo"], "valor": R1["cenario2"]["classico"]["f1_macro"]},
       "hibrido": None,
       "quantico": {"modelo": R1["cenario2"]["quantico"]["modelo"], "valor": R1["cenario2"]["quantico"]["f1_macro"]}},
      {"sprint": "Sprint 2",
       "protocolo": "9 sensores · 1.000 amostras pareadas · hold-out por ciclo",
       "classico": {"modelo": c2_s2_cls["modelo"], "valor": c2_s2_cls["f1_macro"]},
       "hibrido": {"modelo": c2_s2_hib["modelo"], "valor": c2_s2_hib["f1_macro"]},
       "quantico": {"modelo": c2_s2_qp["modelo"], "valor": c2_s2_qp["f1_macro"]}},
      {"sprint": "Sprint 3",
       "protocolo": "serviço integrado · 2.500 inferências · hold-out por ciclo",
       "classico": {"modelo": MODO["classico"]["modelo_cen2"], "valor": MODO["classico"]["f1_macro_cen2"]},
       "hibrido": {"modelo": MODO["quantico"]["modelo_cen2"], "valor": MODO["quantico"]["f1_macro_cen2"]},
       "quantico": {"modelo": MODO["vqc"]["modelo_cen2"], "valor": MODO["vqc"]["f1_macro_cen2"]}},
    ]},
}

json.dump(CONSOLIDADO, open(os.path.join(RES, "consolidado.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

# --------------------------------------------------------------------------
# Figura 1 - pequenos múltiplos, um painel por cenário
# --------------------------------------------------------------------------
SERIES = [("classico", "Clássico"),
          ("hibrido", "Híbrido (features clássicas → quântico)"),
          ("quantico", "Quântico puro / variacional")]
LARG = 0.26

fig, eixos = plt.subplots(1, 2, figsize=(11.6, 5.6))
for ax, (chave, titulo) in zip(eixos, [("cenario1", "Cenário 1 — detecção de anomalia"),
                                       ("cenario2", "Cenário 2 — urgência de manutenção")]):
    bloco = CONSOLIDADO[chave]
    grupos = bloco["grupos"]
    x = np.arange(len(grupos))
    for j, (sk, nome) in enumerate(SERIES):
        desloc = (j - 1) * LARG
        for i, g in enumerate(grupos):
            if g[sk] is None:
                continue
            v = g[sk]["valor"]
            ax.bar(x[i] + desloc, v, LARG * 0.86, color=COR[sk], zorder=3,
                   label=nome if (i == next(k for k, gg in enumerate(grupos) if gg[sk]) ) else None)
            ax.text(x[i] + desloc, v + 0.012, f"{v:.3f}".replace(".", ","),
                    ha="center", va="bottom", fontsize=7.4, color=TINTA)
    ax.set_xticks(x)
    ax.set_xticklabels([g["sprint"] for g in grupos], fontsize=9.4, color=TINTA)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel(bloco["metrica"])
    ax.set_title(titulo, fontsize=10.4, color="#12355B", pad=9, loc="left", fontweight="bold")
    ax.grid(axis="y", color=GRADE, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.set_xlabel("\n".join(f"{g['sprint']}: {g['protocolo']}" for g in grupos),
                  fontsize=7.2, color=TINTA2, labelpad=10, linespacing=1.55)

_alcas, _nomes = eixos[1].get_legend_handles_labels()
fig.legend(_alcas, _nomes, loc="lower left", bbox_to_anchor=(0.008, 0.004), ncol=3,
           frameon=False, fontsize=8.6, columnspacing=2.2, handlelength=1.1)
fig.suptitle("Desempenho por família de modelo nos três sprints",
             fontsize=12.4, color="#12355B", fontweight="bold", x=0.009, ha="left", y=0.99)
fig.text(0.009, 0.932,
         "Cada grupo é uma comparação interna ao seu sprint: o protocolo de avaliação muda entre eles "
         "e está declarado abaixo de cada grupo.",
         fontsize=8.2, color=TINTA2, ha="left")
plt.tight_layout(rect=[0, 0.075, 1, 0.905])
plt.savefig(os.path.join(FIG, "s4_consolidado_cenarios.png"), dpi=170,
            facecolor="white", bbox_inches="tight")
plt.close()
print("figura: s4_consolidado_cenarios.png")

# --------------------------------------------------------------------------
# Figura 2 - captura da réplica estática publicada
# --------------------------------------------------------------------------
ORIGEM = os.environ.get("FORZY_REPLICA_HTML", "")
if ORIGEM and os.path.exists(ORIGEM):
    import asyncio
    from playwright.async_api import async_playwright
    envolto = os.path.join(RES, "_replica_render.html")
    corpo = open(ORIGEM, encoding="utf-8").read()
    open(envolto, "w", encoding="utf-8").write(
        '<!doctype html><html><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<style>:root{color-scheme:light}body{margin:0}</style></head><body>'
        + corpo + "</body></html>")

    async def capturar():
        async with async_playwright() as p:
            b = await p.chromium.launch()
            pg = await b.new_page(viewport={"width": 1400, "height": 1180},
                                  color_scheme="light", device_scale_factor=2)
            await pg.goto("file://" + envolto, wait_until="load")
            await pg.wait_for_timeout(2500)
            await pg.evaluate("""() => { const s = document.getElementById('scrub');
              if (s) { s.value = '19'; s.dispatchEvent(new Event('input', {bubbles:true})); } }""")
            await pg.wait_for_timeout(900)
            await pg.screenshot(path=os.path.join(FIG, "s4_replica_publicada.png"))
            await b.close()
    asyncio.run(capturar())
    os.remove(envolto)
    print("figura: s4_replica_publicada.png")
else:
    print("aviso: FORZY_REPLICA_HTML não definido — captura da réplica não gerada")
