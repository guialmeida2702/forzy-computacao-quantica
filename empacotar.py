# -*- coding: utf-8 -*-
"""
Monta a ENTREGA COMPLETA do Challenge FORZY em um único arquivo .zip.

Estrutura gerada:

    ENTREGA_COMPLETA_FORZY_CQ_2TIAPY_<GRUPO>/
    ├── LEIA-ME.md                      mapa da entrega
    ├── SPRINT1_FORZY_CQ_2TIAPY_<G>/    relatório da sprint (PDF)
    ├── SPRINT2_FORZY_CQ_2TIAP_<G>/
    ├── SPRINT3_FORZY_CQ_2TIAP_<G>/
    ├── SPRINT4_FORZY_CQ_2TIAPY_<G>/    Documentação Final + apresentação
    └── projeto_completo/               o repositório organizado, inteiro

Não há duplicação: o material de apoio de todas as sprints está uma única vez,
dentro de `projeto_completo/`.

Uso:  python3 empacotar.py [NOME_DO_GRUPO]
"""
import os, sys, shutil, zipfile, json, datetime

RAIZ = os.path.dirname(os.path.abspath(__file__))
GRUPO = (sys.argv[1] if len(sys.argv) > 1 else "FORZY_QUANTUM").upper().replace(" ", "_")
SAIDA = os.path.join(RAIZ, "saida_entrega")
NOME_ENTREGA = f"ENTREGA_COMPLETA_FORZY_CQ_2TIAPY_{GRUPO}"
BASE_ENTREGA = os.path.join(SAIDA, NOME_ENTREGA)

ALUNO = "Guilherme Almeida"
RM = "563972"
TURMA = "2TIAPY"
REPO_PROJETO = "https://github.com/guialmeida2702/forzy-computacao-quantica"
REPO_PUBLICADO = "https://github.com/guialmeida2702/forzy-digital-twin"
APP_PUBLICADO = "https://forzy-digital-twin.streamlit.app"

PASTAS = {
    1: f"SPRINT1_FORZY_CQ_2TIAPY_{GRUPO}",
    2: f"SPRINT2_FORZY_CQ_2TIAP_{GRUPO}",
    3: f"SPRINT3_FORZY_CQ_2TIAP_{GRUPO}",
    4: f"SPRINT4_FORZY_CQ_2TIAPY_{GRUPO}",
}
PDFS = {
    1: "SPRINT1_FORZY_CQ_2TIAPY_FORZY_QUANTUM.pdf",
    2: "SPRINT2_FORZY_CQ_2TIAP_FORZY_QUANTUM.pdf",
    3: "SPRINT3_FORZY_CQ_2TIAP_FORZY_QUANTUM.pdf",
    4: "DOCUMENTACAO_FINAL_FORZY_CQ_2TIAPY_FORZY_QUANTUM.pdf",
}
TITULOS = {
    1: "Sprint 1 — Prova de conceito (POC) de QML",
    2: "Sprint 2 — Validação e aprimoramento",
    3: "Sprint 3 — Integração: pipeline híbrido, API e dashboard",
    4: "Sprint 4 — Documentação Final e apresentação",
}
APRESENTACAO = "APRESENTACAO_FINAL_FORZY_CQ_2TIAPY_FORZY_QUANTUM.pptx"

# itens do projeto que entram em projeto_completo/
INCLUIR = ["README.md", "subir_no_github.sh", "empacotar.py", "forzy_qml",
           "sprint1", "sprint2", "sprint3", "sprint4",
           "publicacao_streamlit", "relatorios"]
IGNORAR_NOMES = {"__pycache__", ".git", ".ipynb_checkpoints"}
IGNORAR_SUFIXOS = (".pyc", ".db", ".zip", ".npy")


def copiar(origem, destino):
    """Cópia recursiva ignorando caches, bancos locais e pacotes."""
    if os.path.isfile(origem):
        shutil.copy2(origem, destino)
        return
    shutil.copytree(
        origem, destino,
        ignore=lambda d, nomes: [n for n in nomes
                                 if n in IGNORAR_NOMES or n.endswith(IGNORAR_SUFIXOS)])


if os.path.exists(SAIDA):
    shutil.rmtree(SAIDA)
os.makedirs(BASE_ENTREGA)

# ------------------------------------------------------------ pastas das sprints
paginas = {}
for sp, pasta in PASTAS.items():
    destino = os.path.join(BASE_ENTREGA, pasta)
    os.makedirs(destino)
    origem_pdf = os.path.join(RAIZ, "relatorios", PDFS[sp])
    shutil.copy2(origem_pdf, os.path.join(destino, f"{pasta}.pdf"))
    try:
        import pypdf, warnings
        warnings.filterwarnings("ignore")
        paginas[sp] = len(pypdf.PdfReader(origem_pdf).pages)
    except Exception:
        paginas[sp] = None
    if sp == 4:
        shutil.copy2(os.path.join(RAIZ, "relatorios", APRESENTACAO),
                     os.path.join(destino, f"{pasta}_APRESENTACAO.pptx"))
    print(f"  {pasta}/")

# ------------------------------------------------------------ projeto completo
projeto = os.path.join(BASE_ENTREGA, "projeto_completo")
os.makedirs(projeto)
for item in INCLUIR:
    o = os.path.join(RAIZ, item)
    if os.path.exists(o):
        copiar(o, os.path.join(projeto, item))
print("  projeto_completo/")

# ------------------------------------------------------------ LEIA-ME da entrega
_p = lambda sp: f"{paginas[sp]} páginas" if paginas.get(sp) else "PDF"
leia_me = f"""# Entrega — Challenge FORZY · Computação Quântica e IA

**{ALUNO} — RM {RM} — turma {TURMA} · 2026**

Aprendizado de máquina quântico aplicado à manutenção preditiva de um motor
industrial. Quatro sprints, do primeiro experimento ao produto publicado.

| | |
|---|---|
| **Produto no ar** | {APP_PUBLICADO} |
| **Repositório do projeto** | {REPO_PROJETO} |
| **Repositório do produto** | {REPO_PUBLICADO} |

---

## Por onde começar

**Abra primeiro:** `{PASTAS[4]}/{PASTAS[4]}.pdf` — a Documentação Final
({_p(4)}), que consolida a jornada inteira e referencia todas as evidências.

**A apresentação:** `{PASTAS[4]}/{PASTAS[4]}_APRESENTACAO.pptx` (17 slides).

---

## O que tem nesta pasta

| Pasta | Conteúdo | Tamanho |
|---|---|---|
| `{PASTAS[1]}/` | {TITULOS[1]} | {_p(1)} |
| `{PASTAS[2]}/` | {TITULOS[2]} | {_p(2)} |
| `{PASTAS[3]}/` | {TITULOS[3]} | {_p(3)} |
| `{PASTAS[4]}/` | {TITULOS[4]} | {_p(4)} + 17 slides |
| `projeto_completo/` | O repositório organizado: código, dados, resultados, figuras e os geradores dos documentos | — |

Os arquivos `.npy` do Sprint 2 (janelas e descritores intermediários) ficam fora
do pacote porque são regenerados por `sprint2/src/03_features_janelamento.py` a
partir do dataset de origem, que está incluído.

O material de apoio de **todas** as sprints (scripts, datasets, arquivos de
resultados e figuras) está uma única vez, dentro de `projeto_completo/`, para
não duplicar arquivos. O mapa de navegação está em
`projeto_completo/README.md`.

---

## A resposta curta do projeto

O Challenge pergunta se o aprendizado de máquina quântico tem algo a oferecer à
manutenção preditiva da FORZY. A resposta tem duas partes:

- **Não há vantagem de desempenho.** Em nenhum dos dois cenários, em nenhuma das
  três sprints, um modelo quântico superou o melhor clássico.
- **Há viabilidade de integração.** O serviço entrega diagnósticos no modo
  quântico em 68,4 ms, sustentando 825 ativos por núcleo, e pode rodar em
  paralelo ao clássico sem risco para o cliente.

A recomendação é **adotar a arquitetura, não o modelo**.

---

Entrega gerada em {datetime.date.today().strftime('%d/%m/%Y')}.
Todo número dos quatro documentos é lido programaticamente dos arquivos de
resultados do projeto — nenhum valor foi digitado no texto.
"""
open(os.path.join(BASE_ENTREGA, "LEIA-ME.md"), "w", encoding="utf-8").write(leia_me)

# ------------------------------------------------------------ zip
zip_path = os.path.join(RAIZ, f"{NOME_ENTREGA}.zip")
if os.path.exists(zip_path):
    os.remove(zip_path)
n_arq = 0
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for pasta_raiz, dirs, arqs in os.walk(BASE_ENTREGA):
        dirs[:] = [d for d in dirs if d not in IGNORAR_NOMES]
        for a in sorted(arqs):
            if a.endswith(IGNORAR_SUFIXOS):
                continue
            caminho = os.path.join(pasta_raiz, a)
            z.write(caminho, os.path.join(NOME_ENTREGA,
                                          os.path.relpath(caminho, BASE_ENTREGA)))
            n_arq += 1

print(f"\nPacote: {zip_path}")
print(f"  {n_arq} arquivos  ·  {os.path.getsize(zip_path)/1e6:.1f} MB")

json.dump({
    "entrega": os.path.basename(zip_path),
    "aluno": ALUNO, "rm": RM, "turma": TURMA, "grupo": GRUPO,
    "gerado_em": datetime.datetime.now().isoformat(timespec="seconds"),
    "pastas": PASTAS, "paginas": paginas, "n_arquivos": n_arq,
    "repositorio": REPO_PROJETO, "repositorio_produto": REPO_PUBLICADO,
    "aplicativo": APP_PUBLICADO,
}, open(os.path.join(SAIDA, "inventario.json"), "w", encoding="utf-8"),
   indent=2, ensure_ascii=False)
print(f"Inventário: {os.path.join('saida_entrega', 'inventario.json')}")
