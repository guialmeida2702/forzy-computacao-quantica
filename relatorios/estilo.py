# -*- coding: utf-8 -*-
"""Estilo e utilitarios comuns aos tres relatorios da trilha FORZY."""
import os, base64, html as _html
import pandas as pd

GRUPO = "FORZY QUANTUM"
TURMA = "2TIAPY - 2026"
DISCIPLINA = "Computação Quântica e IA"
ALUNO = "Guilherme Almeida"
RM = "563972"
AUTORIA = f"{ALUNO} — RM {RM}"

FOLHA_ESTILO = """
@page {
  size: A4; margin: 21mm 19mm 20mm 19mm;
  @top-center { content: string(cabecalho); font-family:'Poppins',sans-serif;
                font-size: 7.6pt; color:#7A8896; letter-spacing:.04em; }
  @bottom-left { content: "FORZY | Challenge Computação Quântica e IA | Guilherme Almeida — RM 563972";
                 font-family:'Poppins',sans-serif; font-size:7.4pt; color:#9AA6B2; }
  @bottom-right { content: counter(page) " / " counter(pages);
                  font-family:'Poppins',sans-serif; font-size:7.8pt; color:#12355B; font-weight:600; }
}
@page capa { margin: 0; @top-center{content:none} @bottom-left{content:none} @bottom-right{content:none} }

html { font-size: 10.2pt; }
body { font-family: 'Lora', 'DejaVu Serif', serif; color:#1D2733; line-height:1.52;
       text-align: justify; hyphens: auto; }

.capa { page: capa; height: 297mm; position: relative; page-break-after: always; text-align:left; }
.capa .faixa { position:absolute; top:0; left:0; right:0; height:120mm;
               background: linear-gradient(135deg,#0B2545 0%,#12355B 45%,#7B1E4B 100%); }
.capa .conteudo { position:absolute; top:26mm; left:19mm; right:19mm; color:#fff; }
.capa .marca { font-family:'Poppins',sans-serif; font-size:11pt; letter-spacing:.34em;
               font-weight:700; opacity:.92; }
.capa .disc { font-family:'Poppins',sans-serif; font-size:9.4pt; letter-spacing:.13em;
              margin-top:3mm; opacity:.8; text-transform:uppercase; }
.capa h1 { font-family:'Poppins',sans-serif; font-size:21.5pt; line-height:1.2; margin:8mm 0 0 0;
           font-weight:700; color:#fff; }
.capa .sub { font-family:'Poppins',sans-serif; font-size:11.4pt; margin-top:5mm; font-weight:300;
             opacity:.95; line-height:1.4; }
.capa .bloco { position:absolute; top:132mm; left:19mm; right:19mm; }
.capa .resumo { font-size:10.2pt; color:#33414F; border-left:3px solid #C2185B;
                padding:2mm 0 2mm 5mm; }
.capa .ficha { margin-top:12mm; width:100%; border-collapse:collapse; font-family:'Poppins',sans-serif;
               font-size:9.2pt; }
.capa .ficha td { padding:2.4mm 0; border-bottom:1px solid #E1E7EE; }
.capa .ficha td:first-child { color:#7A8896; width:46mm; text-transform:uppercase;
                              letter-spacing:.08em; font-size:8pt; }
.capa .rodape { position:absolute; bottom:16mm; left:19mm; right:19mm;
                font-family:'Poppins',sans-serif; font-size:8.4pt; color:#9AA6B2;
                border-top:1px solid #E1E7EE; padding-top:3mm; }

h1.sec { string-set: cabecalho content(); font-family:'Poppins',sans-serif; font-size:16pt;
     color:#12355B; margin:0 0 4mm 0; padding-bottom:2.4mm; border-bottom:2.4px solid #C2185B;
     page-break-before: always; page-break-after: avoid; text-align:left; font-weight:700; }
h1.sec.primeira { page-break-before: avoid; }
h2 { font-family:'Poppins',sans-serif; font-size:12.2pt; color:#12355B; margin:7mm 0 2.4mm 0;
     page-break-after: avoid; text-align:left; font-weight:600; }
h3 { font-family:'Poppins',sans-serif; font-size:10.4pt; color:#7B1E4B; margin:5mm 0 1.8mm 0;
     page-break-after: avoid; text-align:left; font-weight:600; }
p { margin: 0 0 2.6mm 0; }
ul, ol { margin:0 0 3mm 0; padding-left:6mm; }
li { margin-bottom:1.2mm; }
code { font-family:'DejaVu Sans Mono',monospace; font-size:8.6pt; background:#F1F4F8; hyphens:none;
       padding:0.4mm 1mm; border-radius:2px; color:#0B2545; }
pre { font-family:'DejaVu Sans Mono',monospace; font-size:7.7pt; background:#0F1E30; color:#DCE6F2;
      padding:3mm 3.5mm; border-radius:4px; line-height:1.42; white-space:pre-wrap;
      text-align:left; page-break-inside:avoid; }
pre.claro { background:#F4F7FB; color:#16283D; border:1px solid #DCE4EE; }

table.dados { width:100%; border-collapse:collapse; font-family:'Poppins',sans-serif;
              font-size:7.9pt; margin:2mm 0 3mm 0; page-break-inside:avoid; }
table.dados th { background:#12355B; color:#fff; padding:1.9mm 2mm; text-align:left;
                 font-weight:600; font-size:7.4pt; hyphens:none; word-break:normal;
                 line-height:1.22; }
table.dados td { padding:1.7mm 2mm; border-bottom:1px solid #E4EAF1; text-align:left;
                 hyphens:none; word-break:normal; }
table.dados tr:nth-child(even) td { background:#F7F9FC; }
table.dados td.num, table.dados th.num { text-align:right; font-variant-numeric: tabular-nums; }
table.dados tr.destaque td { background:#FDECF2 !important; font-weight:600; }
table.dados tr.destaque-v td { background:#E8F5E9 !important; font-weight:600; }

figure { margin:3.5mm 0 4mm 0; page-break-inside:avoid; text-align:center; }
figure img { max-width:100%; }
figcaption { font-family:'Poppins',sans-serif; font-size:7.9pt; color:#5A6875; margin-top:1.6mm;
             text-align:left; line-height:1.4; }
figcaption b { color:#12355B; }
.legenda-tab { page-break-after: avoid; font-family:'Poppins',sans-serif; font-size:7.9pt; color:#5A6875;
               margin:0 0 1mm 0; text-align:left; }
.legenda-tab b { color:#12355B; }

.caixa { border-radius:5px; padding:3mm 4mm; margin:3.5mm 0; page-break-inside:avoid;
         font-size:9.6pt; }
.caixa .rot { font-family:'Poppins',sans-serif; font-size:7.8pt; font-weight:700;
              letter-spacing:.09em; text-transform:uppercase; display:block; margin-bottom:1.4mm; }
.achado { background:#FDECF2; border-left:3.4px solid #C2185B; }
.achado .rot { color:#7B1E4B; }
.nota { background:#F1F4F8; border-left:3.4px solid #12355B; }
.nota .rot { color:#12355B; }
.limite { background:#FFF7E6; border-left:3.4px solid #E08600; }
.limite .rot { color:#9A5B00; }
.ok { background:#E9F5EC; border-left:3.4px solid #2E7D32; }
.ok .rot { color:#1B5E20; }

.sumario { font-family:'Poppins',sans-serif; font-size:9.2pt; }
.sumario div { padding:1.5mm 0; border-bottom:1px dotted #D6DEE8; }
.sumario span { color:#7A8896; margin-right:3mm; font-weight:600; }
.kpis { display:flex; gap:3mm; margin:3mm 0 4mm 0; }
.kpi { flex:1; border:1px solid #E1E7EE; border-top:3px solid #12355B; border-radius:4px;
       padding:2.6mm 3mm; }
.kpi .r { font-family:'Poppins',sans-serif; font-size:7.2pt; color:#7A8896; text-transform:uppercase;
          letter-spacing:.06em; }
.kpi .v { font-family:'Poppins',sans-serif; font-size:15pt; font-weight:700; color:#12355B;
          line-height:1.15; margin-top:.8mm; }
.kpi .d { font-family:'Poppins',sans-serif; font-size:7.4pt; color:#5A6875; margin-top:.6mm; }
.kpi.q { border-top-color:#C2185B; } .kpi.q .v { color:#C2185B; }
.kpi.v { border-top-color:#2E7D32; } .kpi.v .v { color:#2E7D32; }
.ref { font-size:8.8pt; text-indent:-6mm; padding-left:6mm; margin-bottom:2mm; }

/* --- registro de evolução e de pendências (Sprint 4) --- */
table.evolucao { width:100%; border-collapse:collapse; margin:1.6mm 0 4.5mm 0;
                 page-break-inside:avoid; font-size:9.5pt; }
table.evolucao td { padding:1.9mm 0 1.9mm 0; border-bottom:1px solid #E7ECF3;
                    vertical-align:top; text-align:left; }
table.evolucao tr:last-child td { border-bottom:none; }
table.evolucao td.rotulo { font-family:'Poppins',sans-serif; font-size:7.6pt; font-weight:600;
                           letter-spacing:.07em; text-transform:uppercase; color:#7A8896;
                           width:34mm; padding-right:4mm; white-space:nowrap; }
h3 .data-evo { font-family:'Poppins',sans-serif; font-size:8pt; font-weight:600; color:#7A8896;
               letter-spacing:.06em; margin-left:3mm; }
h3 .peso { font-family:'Poppins',sans-serif; font-size:7.4pt; font-weight:700; letter-spacing:.07em;
           text-transform:uppercase; margin-left:3mm; padding:.6mm 2mm; border-radius:3px;
           vertical-align:middle; }
h3 .peso-alta  { background:#FDECF2; color:#7B1E4B; }
h3 .peso-media { background:#FFF7E6; color:#9A5B00; }
h3 .peso-baixa { background:#F1F4F8; color:#12355B; }
"""


def cabecalho_html(titulo_pdf):
    return f"""<!DOCTYPE html><html lang="pt-BR"><head><meta charset="utf-8">
<title>{_html.escape(titulo_pdf)}</title></head><body>"""


def capa(titulo, subtitulo, resumo, ficha, sprint):
    linhas = "".join(f"<tr><td>{_html.escape(k)}</td><td><b>{v}</b></td></tr>" for k, v in ficha.items())
    return f"""
<div class="capa">
  <div class="faixa"></div>
  <div class="conteudo">
    <div class="marca">F O R Z Y &nbsp;&middot;&nbsp; D I G I T A L &nbsp; T W I N</div>
    <div class="disc">{DISCIPLINA} &middot; Challenge FORZY &middot; {sprint}</div>
    <h1>{titulo}</h1>
    <div class="sub">{subtitulo}</div>
  </div>
  <div class="bloco">
    <div class="resumo">{resumo}</div>
    <table class="ficha">{linhas}</table>
  </div>
  <div class="rodape">Documento gerado a partir da execução real dos experimentos. Todo número apresentado neste
  relatório foi extraído dos arquivos de resultados produzidos pelos scripts do projeto
  (semente aleatória 42, resultados reproduzíveis).</div>
</div>"""


def sumario(itens):
    linhas = "".join(f"<div><span>{i+1}.</span>{t}</div>" for i, t in enumerate(itens))
    return f'<h1 class="sec primeira">Sumário</h1><div class="sumario">{linhas}</div>'


def figura(caminho, numero, legenda, largura="100%"):
    with open(caminho, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    return (f'<figure><img src="data:image/png;base64,{b64}" style="width:{largura}">'
            f'<figcaption><b>Figura {numero}.</b> {legenda}</figcaption></figure>')


def _casas_da_coluna(valores, casas_max):
    """Menor número de casas decimais que representa a coluna sem perda visível.

    Evita imprimir 93,3000 ao lado de 80 numa mesma coluna: o número de casas é
    decidido por coluna, e não globalmente.
    """
    import math
    nums = [float(v) for v in valores
            if isinstance(v, (int, float)) and not isinstance(v, bool)
            and v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not nums:
        return 0
    for k in range(0, casas_max + 1):
        if all(abs(v - round(v, k)) < 1e-9 for v in nums):
            return k
    return casas_max


def tabela(df, numero, legenda, destaque=None, destaque_verde=None, alinhar_num=True, casas=4):
    import math
    df = df.copy()
    casas_col = {c: _casas_da_coluna(df[c].tolist(), casas) for c in df.columns}

    def fmt(v, col=None):
        if v is None:
            return "—"
        k = casas_col.get(col, casas)
        if isinstance(v, float):
            if math.isnan(v):
                return "—"
            if k == 0:
                return f"{int(round(v)):,}".replace(",", ".")
            return f"{v:,.{k}f}".replace(",", "@").replace(".", ",").replace("@", ".")
        if isinstance(v, (int,)) and not isinstance(v, bool):
            return f"{v:,}".replace(",", ".")
        return _html.escape(str(v))
    th = "".join(f'<th class="{"num" if alinhar_num and i>0 else ""}">{_html.escape(str(c))}</th>'
                 for i, c in enumerate(df.columns))
    linhas = []
    cols = list(df.columns)
    for _, r in df.iterrows():
        cls = ""
        if destaque and str(r.iloc[0]) in destaque: cls = ' class="destaque"'
        if destaque_verde and str(r.iloc[0]) in destaque_verde: cls = ' class="destaque-v"'
        tds = "".join(f'<td class="{"num" if alinhar_num and i>0 and isinstance(v,(int,float)) else ""}">{fmt(v, cols[i])}</td>'
                      for i, v in enumerate(r))
        linhas.append(f"<tr{cls}>{tds}</tr>")
    return (f'<p class="legenda-tab"><b>Tabela {numero}.</b> {legenda}</p>'
            f'<table class="dados"><thead><tr>{th}</tr></thead><tbody>{"".join(linhas)}</tbody></table>')


def caixa(tipo, rotulo, texto):
    return f'<div class="caixa {tipo}"><span class="rot">{rotulo}</span>{texto}</div>'


def kpis(itens):
    """itens: lista de (rotulo, valor, detalhe, classe)"""
    cel = "".join(f'<div class="kpi {c}"><div class="r">{r}</div><div class="v">{v}</div>'
                  f'<div class="d">{d}</div></div>' for r, v, d, c in itens)
    return f'<div class="kpis">{cel}</div>'


_PADROES_RESIDUO = [
    r"\{n\(", r"\{mil\(", r"\{pct\(", r"\{[A-Za-z_][A-Za-z0-9_]*\[", r"\{_[A-Za-z0-9_]+\}",
    r"\{[A-Za-z_][A-Za-z0-9_]*\}",
]


def verificar_residuos(html):
    """Falha ruidosamente se sobrou expressão de template não interpolada.

    Um bloco escrito com H.append(\"\"\"...\"\"\") em vez de H.append(f\"\"\"...\"\"\")
    imprimiria literalmente {variavel} no PDF. Este guarda-corpo impede que isso
    chegue ao documento final.
    """
    import re
    achados = []
    for pat in _PADROES_RESIDUO:
        for m in re.finditer(pat, html):
            trecho = html[max(0, m.start()-60):m.start()+80].replace("\n", " ")
            achados.append((m.group(0), trecho))
    if achados:
        msg = "\n".join(f"  {a}  ->  ...{t}..." for a, t in achados[:12])
        raise RuntimeError(f"{len(achados)} expressão(ões) de template não interpolada(s):\n{msg}")


def gerar_pdf(html_corpo, destino, titulo_pdf, autor=None):
    autor = autor or AUTORIA
    from weasyprint import HTML, CSS
    verificar_residuos(html_corpo)
    doc = cabecalho_html(titulo_pdf) + html_corpo + "</body></html>"
    HTML(string=doc, base_url=os.path.dirname(os.path.abspath(destino))).write_pdf(
        destino, stylesheets=[CSS(string=FOLHA_ESTILO)])
    try:
        from pypdf import PdfReader, PdfWriter
        r = PdfReader(destino); w = PdfWriter()
        for p in r.pages: w.add_page(p)
        w.add_metadata({"/Title": titulo_pdf, "/Author": autor,
                        "/Subject": f"{DISCIPLINA} - Challenge FORZY - turma {TURMA}",
                        "/Creator": f"{GRUPO} - {AUTORIA}"})
        with open(destino, "wb") as f: w.write(f)
    except Exception as exc:
        print("aviso metadados:", exc)
    return destino
