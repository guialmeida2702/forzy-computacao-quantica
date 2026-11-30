# Challenge FORZY — Computação Quântica e IA

**Aprendizado de máquina quântico aplicado à manutenção preditiva de um motor industrial.**
Quatro sprints, do primeiro experimento ao produto publicado e à documentação final.

| | |
|---|---|
| **Aluno** | Guilherme Almeida — RM 563972 |
| **Turma** | 2TIAPY · 2026 |
| **Disciplina** | Computação Quântica e IA — Challenge FORZY |
| **Produto publicado** | https://forzy-digital-twin.streamlit.app |
| **Repositório no GitHub** | https://github.com/guialmeida2702/forzy-digital-twin |

---

## Repositórios

| Repositório | O que contém | Situação |
|---|---|---|
| [forzy-digital-twin](https://github.com/guialmeida2702/forzy-digital-twin) | o pacote de publicação do produto, com estrutura plana, que alimenta o aplicativo no ar | **publicado** |
| `forzy-computacao-quantica` | o projeto completo das quatro sprints: código, datasets, resultados, figuras e os quatro documentos | pronto para publicar |

O primeiro é um recorte do segundo: os mesmos artefatos `.pkl`, o mesmo
`forzy_qml/features.py` e a mesma lógica de inferência, reorganizados para o deploy.
A diferença entre eles está documentada na seção 3 da Documentação Final.

> **Para publicar o projeto completo:** de dentro desta pasta, rode
> `bash subir_no_github.sh`. O script inicializa o repositório local, cria o
> repositório público `forzy-computacao-quantica` e faz o push; se o GitHub CLI
> não estiver instalado e autenticado, ele diz exatamente o que fazer à mão.
> Depois de publicar, troque a linha acima por um link e atualize `URL_REPO` em
> `relatorios/gerar_documentacao_final.py`, reemitindo o PDF.

---

## A resposta curta

O Challenge pergunta se o aprendizado de máquina quântico tem algo a oferecer à
manutenção preditiva da FORZY. A resposta que este projeto sustenta, com evidência
executada, tem duas partes:

- **Não há vantagem de desempenho.** Em nenhum dos dois cenários, em nenhuma das três
  sprints, um modelo quântico superou o melhor clássico.
- **Há viabilidade de integração.** O serviço entrega diagnósticos no modo quântico em
  **68,4 ms**, sustentando **825 ativos por núcleo**, e pode rodar em paralelo ao
  clássico sem risco para o cliente.

A recomendação, portanto, é **adotar a arquitetura, não o modelo**.

---

## Por onde começar

| Se você quer… | Abra |
|---|---|
| A visão completa do projeto | `relatorios/DOCUMENTACAO_FINAL_FORZY_CQ_2TIAPY_FORZY_QUANTUM.pdf` |
| A apresentação | `relatorios/APRESENTACAO_FINAL_FORZY_CQ_2TIAPY_FORZY_QUANTUM.pptx` |
| O detalhe técnico de uma etapa | o relatório da sprint correspondente, em `relatorios/` |
| Ver o produto funcionando | https://forzy-digital-twin.streamlit.app |
| Entender o pipeline em 30 linhas | `forzy_qml/features.py` e `sprint3/api/servico_inferencia.py` |
| Reproduzir um número | o script que o gerou, em `sprintN/src/`, e o arquivo em `sprintN/results/` |

---

## Os quatro documentos

| Documento | Páginas | O que responde |
|---|---|---|
| `SPRINT1_FORZY_CQ_2TIAPY_FORZY_QUANTUM.pdf` | 24 | O QML funciona neste problema? |
| `SPRINT2_FORZY_CQ_2TIAP_FORZY_QUANTUM.pdf` | 29 | Resiste a ruído, deriva e anomalias mascaradas? |
| `SPRINT3_FORZY_CQ_2TIAP_FORZY_QUANTUM.pdf` | 24 | Cabe em um produto funcional? |
| `DOCUMENTACAO_FINAL_FORZY_CQ_2TIAPY_FORZY_QUANTUM.pdf` | 26 | O que isso tudo significa, e o que ficou pendente? |

Todo número impresso nesses documentos é lido programaticamente dos arquivos de
resultados — nenhum valor é digitado no texto. Os geradores estão em `relatorios/`.

---

## Estrutura

```
.
├── README.md                     este arquivo
├── forzy_qml/
│   └── features.py               etapa clássica do pipeline (72 descritores)
│                                 MESMO módulo em treino e em inferência
├── sprint1/                      prova de conceito
│   ├── src/                      01 dataset · 02 estudo de codificação
│   │                             03 experimento QML · 04 validação no Qiskit Aer
│   ├── data/                     dataset de 1.500 leituras (5 sensores)
│   ├── results/                  métricas, estudo de codificação, logs
│   └── figures/                  ROC, matrizes, curvas de aprendizado, custo
├── sprint2/                      validação e arquitetura híbrida
│   ├── src/                      01 dataset v2 · 03 janelamento · 04 calibração
│   │                             05 benchmark · 06 escalabilidade e ruído NISQ
│   │                             07 exportação dos modelos
│   ├── data/                     dataset de 6.000 leituras (9 sensores, 8 ciclos)
│   ├── results/                  benchmark, calibração, robustez, NISQ, escalabilidade
│   └── figures/
├── sprint3/                      produto funcional
│   ├── api/
│   │   ├── servico_inferencia.py motor híbrido, 4 modos, persistência SQLite
│   │   └── main.py               API REST (FastAPI, 7 rotas, OpenAPI em /docs)
│   ├── dashboard/
│   │   ├── app.py                painel do gêmeo digital (Streamlit + Plotly)
│   │   ├── fonte_dados.py        acesso por HTTP ou motor em processo
│   │   └── replica_estatica.html réplica navegável com 360 respostas gravadas
│   ├── modelos/                  7 artefatos .pkl + manifesto versionado (v1.1.0)
│   ├── src/                      diagrama, avaliação integrada, teste da API, capturas
│   ├── results/                  latência, vazão, exemplos de requisição/resposta
│   └── figures/
├── sprint4/                      documentação e fechamento
│   ├── src/
│   │   ├── 01_figuras_consolidadas.py
│   │   └── 02_apresentacao_final.js
│   ├── results/                  consolidado · evolucao · pendencias (.json)
│   └── figures/
├── publicacao_streamlit/         o repositório publicado (estrutura plana)
├── relatorios/
│   ├── estilo.py                 folha de estilo comum aos documentos
│   ├── gerar_relatorio_sprint1.py · sprint2 · sprint3
│   ├── gerar_documentacao_final.py
│   └── *.pdf · *.pptx            os entregáveis
└── empacotar.py                  monta as pastas de entrega e o pacote .zip
```

---

## Como executar

### O produto

```bash
pip install qiskit==2.5.2 qiskit-machine-learning==0.9.1 scikit-learn==1.8.0 \
            imbalanced-learn==0.14.2 fastapi uvicorn streamlit plotly

# arquitetura de referência: API e painel como processos independentes
cd sprint3 && uvicorn api.main:app --port 8000          # terminal 1
FORZY_API=http://localhost:8000 streamlit run dashboard/app.py   # terminal 2

# processo único (o modo usado na publicação)
cd sprint3 && FORZY_FONTE=local streamlit run dashboard/app.py
```

A documentação da API fica em `http://localhost:8000/docs`.
A primeira carga leva de 20 a 40 s: o serviço pré-computa os statevectors dos vetores
de suporte do kernel quântico. Sem esse aquecimento, cada inferência quântica custaria
cerca de 12 s; com ele, a latência medida fica em torno de 68 ms.

### A trilha completa

```bash
python3 sprint1/src/01_gerar_dataset.py        && python3 sprint1/src/02_estudo_codificacao.py
python3 sprint1/src/03_experimento_qml.py      && python3 sprint1/src/04_validacao_aer.py
python3 sprint2/src/01_gerar_dataset_v2.py     && python3 sprint2/src/03_features_janelamento.py
python3 sprint2/src/04_calibracao_quantica.py  && python3 sprint2/src/05_benchmark.py
python3 sprint2/src/06_escalabilidade_ruido.py && python3 sprint2/src/07_exportar_modelos.py
python3 sprint3/src/01_diagrama_arquitetura.py && python3 sprint3/src/02_avaliacao_integrada.py
python3 sprint3/src/03_teste_api.py            && python3 sprint3/src/04_capturas_dashboard.py
python3 sprint4/src/01_figuras_consolidadas.py
```

### Os documentos

```bash
pip install weasyprint
cd relatorios && for s in 1 2 3; do python3 gerar_relatorio_sprint$s.py; done
python3 gerar_documentacao_final.py
node ../sprint4/src/02_apresentacao_final.js    # requer PPTX_SKILL definido
```

---

## O que não está versionado

Três coisas ficam fora do Git, e o `.gitignore` registra o motivo de cada uma:

- `sprint2/data/*.npy` — janelas e descritores intermediários, regenerados por
  `sprint2/src/03_features_janelamento.py`. O dataset de origem
  (`forzy_motor_sprint2.csv`, 6.000 leituras) está versionado.
- `publicacao_streamlit/` — o recorte deste projeto preparado para deploy, que tem
  repositório próprio em
  [forzy-digital-twin](https://github.com/guialmeida2702/forzy-digital-twin).
- Caches do Python, o banco local de inferências (`*.db`) e os pacotes `.zip`
  gerados pelo `empacotar.py`.

Tudo o mais — código, dataset, arquivos de resultados, figuras, os quatro PDFs e a
apresentação — está versionado, porque é o que sustenta cada número dos documentos.

---

## Reprodutibilidade

- **Semente 42** em toda a trilha: os datasets são bit-idênticos entre execuções.
- **Modelos v1.1.0**, com manifesto versionado em `sprint3/modelos/manifesto_modelos.json`:
  ZZFeatureMap(reps=2, linear), 4 qubits, faixa angular `[0, π/2]`, janela de 15 minutos,
  72 descritores clássicos, ansatz RealAmplitudes(reps=2).
- **Protocolo de avaliação:** hold-out por ciclo de produção (treino nos ciclos 1–6, teste
  nos ciclos 7–8), com descarte das janelas que cruzam fronteira de ciclo. Uma partição
  aleatória daria AUC 0,9997 para qualquer modelo; o protocolo por ciclo dá 0,9992 e é o
  que permite distinguir os modelos entre si.
- **Validação do kernel:** o simulador Aer *statevector* reproduz a primitiva de referência
  com diferença máxima de 2,0 × 10⁻¹⁵; o backend *qasm* com 4.096 shots apresenta erro
  médio de 0,00376, contra 0,00471 previstos pelo modelo binomial.

---

## Uma nota sobre honestidade metodológica

Este repositório contém resultados desfavoráveis ao caminho quântico, e eles não foram
suavizados. Três exemplos, todos documentados:

- O QSVC entregava AUC **0,4268** com a faixa angular que a especificação indicava. A
  calibração levou a **0,9974** — e esse intervalo é maior que qualquer diferença entre
  famílias de modelo medida no projeto.
- Sob anomalias mascaradas, o modelo quântico puro detecta **26,0%** dos casos, contra
  98,7% do clássico. O número está no relatório do Sprint 2 e na documentação final.
- O estudo de escalabilidade do Cenário 2 **não foi concluído** acima de 2.000 amostras,
  porque o custo tornou-se proibitivo. A lacuna está registrada como pendência, com a
  justificativa e a melhoria proposta.
