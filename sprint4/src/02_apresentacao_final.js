// FORZY / Sprint 4 — gerador do material de apresentação final (.pptx)
//
// Não há desenvolvimento novo: os números vêm dos arquivos de resultados das
// sprints 1, 2 e 3, lidos aqui, e as figuras são as mesmas dos relatórios.
//
//   node sprint4/src/02_apresentacao_final.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const BASE = path.resolve(__dirname, "..", "..");
const ler = (p) => JSON.parse(fs.readFileSync(path.join(BASE, p), "utf8"));
const R1 = ler("sprint1/results/resultados_sprint1.json");
const EST = ler("sprint1/results/estudo_codificacao.json");
const BM = ler("sprint2/results/resultados_benchmark_sprint2.json");
const EN = ler("sprint2/results/escalabilidade_ruido.json");
const CAL = ler("sprint2/results/calibracao_quantica.json");
const INFO = ler("sprint2/results/info_features.json");
const RD1 = ler("sprint1/results/resumo_dataset_sprint1.json");
const RD2 = ler("sprint2/results/resumo_dataset_sprint2.json");
const AV = ler("sprint3/results/avaliacao_integrada.json");
const MF = ler("sprint3/modelos/manifesto_modelos.json");
const REPL = ler("sprint3/results/replica_concordancia.json");
const PEND = ler("sprint4/results/pendencias.json");
const EVO = ler("sprint4/results/evolucao.json");

const busca = (lst, nome) => lst.find((r) => r.modelo === nome);
const MODO = Object.fromEntries(AV.map((r) => [r.modo, r]));
const CONC = Object.fromEntries(REPL.concordancia.map((r) => [r.modo, r]));
const c1cls = busca(BM.cenario1, "SVM-RBF (clássico)");
const c1hib = busca(BM.cenario1, "Híbrido: features clássicas + QSVC");
const c1qp = busca(BM.cenario1, "Quântico puro: leitura instantânea + QSVC");
const c2rf = busca(BM.cenario2, "Random Forest (clássico)");
const c2hib = busca(BM.cenario2, "Híbrido: features clássicas + QSVC");
const c2qp = busca(BM.cenario2, "Quântico puro: leitura instantânea + QSVC");
const rob = Object.fromEntries(BM.robustez_cenario1.map((r) => [r.modelo, r]));
const aucs = EST.qsvc.map((r) => r.AUC);
const AUC_MIN = Math.min(...aucs), AUC_MAX = Math.max(...aucs);
const NISQ_MIN = Math.min(...EN.nisq.map((r) => r.AUC));
const P5000 = EN.ponto_5000;

const num = (v, k = 4) => Number(v).toFixed(k).replace(".", ",");
const pct = (v, k = 1) => num(v * 100, k) + "%";
const mil = (v) => Math.round(v).toLocaleString("pt-BR");

// --------------------------------------------------------------- tema
const THEME = {
  name: "FORZY Quantum",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "141821", lt1: "FFFFFF", dk2: "0B2545", lt2: "F1F4F8",
    accent1: "C2185B", accent2: "2A6EBB", accent3: "00A88A",
    accent4: "7B1E4B", accent5: "12355B", accent6: "5B6875",
    hlink: "2A6EBB", folHlink: "7B1E4B",
  },
};
const CL = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";            // 13,333 x 7,5 pol
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "Guilherme Almeida - RM 563972";
pres.company = "Challenge FORZY";
pres.title = "Documentacao Final - Challenge FORZY";
const C = pres.SchemeColor;

const W = 13.333, M = 0.62;              // largura e margem
const LARG = W - 2 * M;

// --------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "ESCURO", background: { color: CL.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 2.35, w: LARG, h: 1.6,
      fontSize: 40, bold: true, color: C.background1, align: "left", valign: "bottom" }, text: " " } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 4.05, w: LARG * 0.78, h: 1.5,
      fontSize: 16, color: "BCCBDD", align: "left", valign: "top" }, text: " " } },
  ],
});

pres.defineSlideMaster({
  title: "SECAO", background: { color: CL.accent5 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 2.9, w: LARG, h: 1.2,
      fontSize: 34, bold: true, color: C.background1, align: "left", valign: "bottom" }, text: " " } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 4.2, w: LARG * 0.72, h: 1.2,
      fontSize: 15, color: "C6D3E4", align: "left", valign: "top" }, text: " " } },
  ],
  slideNumber: { x: W - M - 0.6, y: 6.86, w: 0.6, h: 0.3, fontSize: 10, color: "8EA3BE", align: "right" },
});

pres.defineSlideMaster({
  title: "CLARO", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.44, w: LARG, h: 0.72,
      fontSize: 28, bold: true, color: CL.accent5, align: "left", valign: "middle" }, text: " " } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 1.22, w: LARG, h: 5.3,
      fontSize: 15, color: C.text1, align: "left", valign: "top" }, text: " " } },
    { text: { text: "Challenge FORZY · Computação Quântica e IA · Guilherme Almeida — RM 563972",
      options: { x: M, y: 6.86, w: 9.4, h: 0.3, fontSize: 9, color: "8894A4", isTextBox: true, margin: 0 } } },
  ],
  slideNumber: { x: W - M - 0.6, y: 6.86, w: 0.6, h: 0.3, fontSize: 10, color: "8894A4", align: "right" },
});

pres.defineSlideMaster({
  title: "FIGURA", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.44, w: LARG, h: 0.72,
      fontSize: 28, bold: true, color: CL.accent5, align: "left", valign: "middle" }, text: " " } },
    { text: { text: "Challenge FORZY · Computação Quântica e IA · Guilherme Almeida — RM 563972",
      options: { x: M, y: 6.86, w: 9.4, h: 0.3, fontSize: 9, color: "8894A4", isTextBox: true, margin: 0 } } },
  ],
  slideNumber: { x: W - M - 0.6, y: 6.86, w: 0.6, h: 0.3, fontSize: 10, color: "8894A4", align: "right" },
});

// --------------------------------------------------------------- utilitários
let nf = 0;
const FIG = (rel) => path.join(BASE, rel);

/** Cartão de número grande. */
function stat(s, x, y, w, rotulo, valor, detalhe, cor, nome) {
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h: 1.78, rectRadius: 0.06,
    fill: { color: CL.lt2 }, line: { color: "E1E7EE", width: 1 }, objectName: nome + "-fundo" });
  s.addText(rotulo.toUpperCase(), { x: x + 0.22, y: y + 0.16, w: w - 0.44, h: 0.3,
    fontSize: 9.5, bold: true, color: "7A8896", charSpacing: 1.2, isTextBox: true, margin: 0 });
  s.addText(valor, { x: x + 0.22, y: y + 0.44, w: w - 0.44, h: 0.72,
    fontSize: 34, bold: true, color: cor, fontFace: THEME.headFontFace, isTextBox: true, margin: 0 });
  s.addText(detalhe, { x: x + 0.22, y: y + 1.18, w: w - 0.44, h: 0.5,
    fontSize: 11, color: "5B6875", isTextBox: true, margin: 0, valign: "top" });
}

/** Cartão de texto com marcador numerado. */
function cartao(s, x, y, w, h, numero, titulo, texto, cor, nome) {
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.06,
    fill: { color: C.background1 }, line: { color: "DCE4EE", width: 1 },
    shadow: { type: "outer", color: "0B2545", opacity: 0.1, blur: 10, offset: 2, angle: 90 },
    objectName: nome });
  s.addShape(pres.ShapeType.ellipse, { x: x + 0.26, y: y + 0.26, w: 0.44, h: 0.44,
    fill: { color: cor }, line: { color: cor, width: 0 } });
  s.addText(String(numero), { x: x + 0.26, y: y + 0.26, w: 0.44, h: 0.44, fontSize: 14, bold: true,
    color: "FFFFFF", align: "center", valign: "middle", isTextBox: true, margin: 0 });
  s.addText(titulo, { x: x + 0.86, y: y + 0.24, w: w - 1.12, h: 0.5, fontSize: 15, bold: true,
    color: CL.accent5, fontFace: THEME.headFontFace, isTextBox: true, margin: 0, valign: "middle" });
  s.addText(texto, { x: x + 0.28, y: y + 0.86, w: w - 0.56, h: h - 1.1, fontSize: 12.5,
    color: "3A4654", isTextBox: true, margin: 0, valign: "top", lineSpacingMultiple: 1.15 });
}

/** Figura centrada sob o título, respeitando a área útil. */
function figura(s, rel, legenda, maxW, maxH, yTopo) {
  const sharp = require("child_process");
  const dim = JSON.parse(sharp.execSync(
    `python3 -c "from PIL import Image;im=Image.open('${FIG(rel)}');import json;print(json.dumps(im.size))"`
  ).toString());
  const r = dim[0] / dim[1];
  let w = maxW, h = w / r;
  if (h > maxH) { h = maxH; w = h * r; }
  const x = (W - w) / 2;
  s.addImage({ path: FIG(rel), x, y: yTopo, w, h, objectName: "figura-" + (++nf) });
  if (legenda) {
    s.addText(legenda, { x: M, y: yTopo + h + 0.12, w: LARG, h: 0.52, fontSize: 11,
      color: "5B6875", align: "center", isTextBox: true, margin: 0, italic: true });
  }
}

// =================================================================== SLIDES
// 1 — abertura
pres.addSection({ title: "Abertura" });
let s = pres.addSlide({ masterName: "ESCURO", sectionTitle: "Abertura" });
s.addText("F O R Z Y   ·   D I G I T A L   T W I N", { x: M, y: 1.5, w: LARG, h: 0.4,
  fontSize: 13, bold: true, color: "8EA3BE", charSpacing: 3, isTextBox: true, margin: 0 });
s.addText("Computação Quântica e IA · Challenge FORZY · Sprint 4", { x: M, y: 1.9, w: LARG, h: 0.35,
  fontSize: 13, color: "A8BBD2", isTextBox: true, margin: 0 });
s.addText("QML integrado ao Digital Twin", { placeholder: "title" });
s.addText("Documentação final: da prova de conceito ao produto publicado — e a resposta honesta à pergunta do Challenge.",
  { placeholder: "body" });
s.addText([
  { text: "Guilherme Almeida", options: { bold: true, color: "FFFFFF", fontSize: 15, breakLine: true } },
  { text: "RM 563972  ·  Turma 2TIAPY  ·  2026", options: { color: "A8BBD2", fontSize: 13 } },
], { x: M, y: 5.95, w: 6.5, h: 0.8, isTextBox: true, margin: 0 });
s.addText(["forzy-digital-twin.streamlit.app",
           "github.com/guialmeida2702/forzy-computacao-quantica"].join("\n"),
  { x: W - M - 6.2, y: 5.95, w: 6.2, h: 0.8, fontSize: 12, color: "8EA3BE", align: "right",
    isTextBox: true, margin: 0 });
s.addNotes("Apresentação da documentação final do Challenge FORZY. O produto está no ar e pode ser aberto durante a banca.");

// 2 — a pergunta
pres.addSection({ title: "O problema" });
s = pres.addSlide({ masterName: "CLARO", sectionTitle: "O problema" });
s.addText("A pergunta que o Challenge faz", { placeholder: "title" });
s.addText("A FORZY opera gêmeos digitais de ativos industriais. O ativo deste Challenge é um motor de indução trifásico de 220 V e 7,5 kW, com 9 sensores lidos a cada minuto. O problema não é coletar dados — é decidir.",
  { x: M, y: 1.22, w: LARG * 0.62, h: 1.0, fontSize: 15, color: C.text1, isTextBox: true, margin: 0,
    lineSpacingMultiple: 1.2 });
cartao(s, M, 2.42, 5.9, 1.75, 1, "Detecção de anomalia",
  "O ativo está operando fora do padrão agora? Classificação binária: normal contra anomalia.",
  CL.accent2, "cartao-cen1");
cartao(s, M, 4.34, 5.9, 1.75, 2, "Urgência de manutenção",
  "Com que urgência o ativo precisa de intervenção? Três classes: normal, alerta e crítico.",
  CL.accent4, "cartao-cen2");
s.addShape(pres.ShapeType.roundRect, { x: M + 6.3, y: 2.42, w: LARG - 6.3, h: 3.67, rectRadius: 0.06,
  fill: { color: CL.dk2 }, line: { width: 0 }, objectName: "bloco-pergunta" });
s.addText("E SOBRE ESSE PROBLEMA, A PERGUNTA DA DISCIPLINA", { x: M + 6.62, y: 2.74, w: LARG - 6.94, h: 0.4,
  fontSize: 10, bold: true, color: "8EA3BE", charSpacing: 1.1, isTextBox: true, margin: 0 });
s.addText("O aprendizado de máquina quântico tem algo a oferecer aqui, hoje?",
  { x: M + 6.62, y: 3.14, w: LARG - 6.94, h: 1.5, fontSize: 25, bold: true, color: "FFFFFF",
    fontFace: THEME.headFontFace, isTextBox: true, margin: 0, lineSpacingMultiple: 1.05 });
s.addText("Não como exercício de estilo — em comparação direta com modelos clássicos maduros, sob as mesmas métricas e o mesmo protocolo de avaliação.",
  { x: M + 6.62, y: 4.72, w: LARG - 6.94, h: 1.1, fontSize: 13, color: "BCCBDD", isTextBox: true,
    margin: 0, lineSpacingMultiple: 1.15 });
s.addNotes("O enquadramento importa: a comparação é contra modelos clássicos maduros, não contra um baseline fraco.");

// 3 — a jornada
s = pres.addSlide({ masterName: "CLARO", sectionTitle: "O problema" });
s.addText("Quatro sprints, quatro perguntas", { placeholder: "title" });
const JORNADA = [
  ["1", "Prova de conceito", "O QML funciona?", `${mil(RD1.n_registros)} leituras · 5 sensores\nQSVC e VQC contra SVM-RBF e Random Forest`, CL.accent2],
  ["2", "Validação", "Resiste a condições realistas?", `${mil(RD2.n_registros)} leituras · 9 sensores · ${RD2.n_ciclos} ciclos\nRuído, deriva e ${mil(RD2.n_adversarial)} amostras adversariais`, CL.accent3],
  ["3", "Integração", "Cabe em um produto?", "Serviço com 4 modos · API REST com 7 rotas\nPainel do gêmeo digital e governança", CL.accent1],
  ["4", "Fechamento", "O que isso tudo significa?", "Documentação final, apresentação\ne repositório organizado", CL.accent4],
];
JORNADA.forEach(([n, titulo, pergunta, detalhe, cor], i) => {
  const x = M + i * (LARG / 4);
  const w = LARG / 4 - 0.22;
  s.addShape(pres.ShapeType.roundRect, { x, y: 1.5, w, h: 4.6, rectRadius: 0.06,
    fill: { color: i === 3 ? CL.lt2 : C.background1 }, line: { color: "DCE4EE", width: 1 },
    objectName: "jornada-" + n });
  s.addShape(pres.ShapeType.ellipse, { x: x + 0.3, y: 1.84, w: 0.56, h: 0.56,
    fill: { color: cor }, line: { width: 0 } });
  s.addText(n, { x: x + 0.3, y: 1.84, w: 0.56, h: 0.56, fontSize: 18, bold: true, color: "FFFFFF",
    align: "center", valign: "middle", isTextBox: true, margin: 0 });
  s.addText(titulo, { x: x + 0.3, y: 2.56, w: w - 0.6, h: 0.42, fontSize: 16, bold: true,
    color: CL.accent5, fontFace: THEME.headFontFace, isTextBox: true, margin: 0 });
  s.addText(pergunta, { x: x + 0.3, y: 3.0, w: w - 0.6, h: 0.9, fontSize: 14, italic: true,
    color: cor, isTextBox: true, margin: 0, lineSpacingMultiple: 1.1 });
  s.addText(detalhe, { x: x + 0.3, y: 3.95, w: w - 0.6, h: 1.9, fontSize: 11.5, color: "5B6875",
    isTextBox: true, margin: 0, valign: "top", lineSpacingMultiple: 1.2 });
});
s.addText("Cada sprint desfaz uma ilusão criada pela anterior.", { x: M, y: 6.28, w: LARG, h: 0.4,
  fontSize: 13, italic: true, color: "5B6875", isTextBox: true, margin: 0 });
s.addNotes("O fio condutor: não são três experimentos independentes.");

// 4 — arquitetura
s = pres.addSlide({ masterName: "FIGURA", sectionTitle: "O problema" });
s.addText("A solução construída, de ponta a ponta", { placeholder: "title" });
figura(s, "sprint3/figures/s3_arquitetura_end_to_end.png",
  "Da leitura dos sensores à decisão exibida no gêmeo digital. O classificador é trocável em um único ponto do pipeline.",
  11.6, 4.55, 1.3);
s.addNotes("O ponto central: forzy_qml/features.py é o mesmo módulo em treino e em inferência.");

// 5 — Sprint 1
pres.addSection({ title: "Sprint 1 — POC" });
s = pres.addSlide({ masterName: "SECAO", sectionTitle: "Sprint 1 — POC" });
s.addText("Sprint 1 — a prova de conceito", { placeholder: "title" });
s.addText("Um empate técnico que parecia promissor — e um achado que mudou a condução de todo o resto.",
  { placeholder: "body" });

s = pres.addSlide({ masterName: "CLARO", sectionTitle: "Sprint 1 — POC" });
s.addText("Empate no Cenário 1, derrota no Cenário 2", { placeholder: "title" });
stat(s, M, 1.34, 2.86, "Cenário 1 · clássico", num(R1.cenario1.classico.auc_roc),
  "AUC-ROC · SVM-RBF", CL.accent2, "s1-cls");
stat(s, M + 3.0, 1.34, 2.86, "Cenário 1 · quântico", num(R1.cenario1.quantico.auc_roc),
  "AUC-ROC · QSVC ZZFeatureMap", CL.accent1, "s1-qsvc");
stat(s, M + 6.0, 1.34, 2.86, "Cenário 2 · clássico", num(R1.cenario2.classico.f1_macro),
  "F1 macro · Random Forest", CL.accent2, "s1-rf");
stat(s, M + 9.0, 1.34, 2.86, "Cenário 2 · quântico", num(R1.cenario2.quantico.f1_macro),
  "F1 macro · VQC RealAmplitudes", CL.accent1, "s1-vqc");
s.addShape(pres.ShapeType.roundRect, { x: M, y: 3.42, w: LARG, h: 1.12, rectRadius: 0.06,
  fill: { color: "FDECF2" }, line: { width: 0 }, objectName: "faixa-custo" });
s.addText([
  { text: "O custo não empata.  ", options: { bold: true, color: CL.accent4 } },
  { text: `Treinar o VQC custou ${num(R1.cenario2.quantico.tempo_treino_s, 1)} s contra ${num(R1.cenario2.classico.tempo_treino_s, 4)} s do Random Forest — um fator de ${mil(R1.cenario2.quantico.tempo_treino_s / R1.cenario2.classico.tempo_treino_s)}.`,
    options: { color: "3A4654" } },
], { x: M + 0.32, y: 3.42, w: LARG - 0.64, h: 1.12, fontSize: 15, isTextBox: true, margin: 0,
  valign: "middle", lineSpacingMultiple: 1.15 });
cartao(s, M, 4.76, LARG / 2 - 0.16, 1.62, 1, "O que o empate sugeria",
  "No Cenário 1, o kernel quântico acompanha o SVM-RBF. Sozinho, esse número justificaria seguir adiante com otimismo.",
  CL.accent2, "s1-leitura-a");
cartao(s, M + LARG / 2 + 0.16, 4.76, LARG / 2 - 0.16, 1.62, 2, "O que a Sprint 2 revelou",
  "O empate dependia de uma escolha de codificação — e não sobreviveu a dados com ruído e anomalias mascaradas.",
  CL.accent1, "s1-leitura-b");
s.addNotes("Guardar o número do custo: 577 vezes. É o argumento que reaparece na conclusão.");

// 6 — concentração de kernel
s = pres.addSlide({ masterName: "CLARO", sectionTitle: "Sprint 1 — POC" });
s.addText("O achado que mudou o projeto: concentração de kernel", { placeholder: "title" });
s.addImage({ path: FIG("sprint1/figures/s1_estudo_codificacao_qsvc.png"),
  x: M, y: 1.38, w: 7.0, h: 3.97, objectName: "fig-codificacao" });
stat(s, M + 7.3, 1.38, LARG - 7.3, "Pior faixa angular", num(AUC_MIN),
  "AUC-ROC · faixa [-π, π]", "5B6875", "codif-pior");
stat(s, M + 7.3, 3.3, LARG - 7.3, "Melhor faixa angular", num(AUC_MAX),
  "AUC-ROC · faixa [0, π/2]", CL.accent3, "codif-melhor");
s.addText([
  { text: `${num((AUC_MAX - AUC_MIN) * 100, 1)} pontos percentuais de AUC`, options: { bold: true, color: CL.accent1, breakLine: true } },
  { text: "separam o modelo inútil do competitivo — só trocando a faixa de codificação. É mais que qualquer diferença entre famílias de modelo medida neste projeto.", options: { color: "3A4654" } },
], { x: M + 7.3, y: 5.3, w: LARG - 7.3, h: 1.4, fontSize: 13.5, isTextBox: true, margin: 0,
  lineSpacingMultiple: 1.15 });
s.addText("Uma comparação clássico contra quântico que não calibre a codificação mede a calibração, não a tecnologia.",
  { x: M, y: 5.52, w: 7.0, h: 0.8, fontSize: 13, italic: true, color: "5B6875", isTextBox: true,
    margin: 0, lineSpacingMultiple: 1.15 });
s.addNotes("Efeito descrito por Thanasilp et al. (Nature Communications, 2024). Encontrá-lo na prática mudou a condução do trabalho.");

// 7 — Sprint 2 divisor
pres.addSection({ title: "Sprint 2 — validação" });
s = pres.addSlide({ masterName: "SECAO", sectionTitle: "Sprint 2 — validação" });
s.addText("Sprint 2 — a validação", { placeholder: "title" });
s.addText("Dados realistas, protocolo honesto e a descoberta de onde o desempenho realmente mora.",
  { placeholder: "body" });

// 8 — benchmark consolidado
s = pres.addSlide({ masterName: "FIGURA", sectionTitle: "Sprint 2 — validação" });
s.addText("O resultado consolidado das três sprints", { placeholder: "title" });
figura(s, "sprint4/figures/s4_consolidado_cenarios.png",
  "A barra híbrida fica sempre entre as outras duas: a etapa clássica recupera a maior parte do que o quântico puro perde.",
  11.9, 4.5, 1.34);
s.addNotes("A comparação é válida dentro de cada sprint — os protocolos mudam entre eles, e estão declarados na figura.");

// 9 — robustez
s = pres.addSlide({ masterName: "CLARO", sectionTitle: "Sprint 2 — validação" });
s.addText("Onde o quântico puro quebra: anomalias mascaradas", { placeholder: "title" });
s.addText(`O Sprint 2 injetou ${mil(RD2.n_adversarial)} anomalias adversariais — a leitura instantânea parece normal e só a trajetória recente denuncia o problema.`,
  { x: M, y: 1.2, w: LARG, h: 0.5, fontSize: 14.5, color: "3A4654", isTextBox: true, margin: 0 });
const ROB = [
  ["Clássico", rob["Random Forest (clássico)"], CL.accent2],
  ["Híbrido", rob["Híbrido: features clássicas + QSVC"], CL.accent3],
  ["Quântico puro", rob["Quântico puro: leitura instantânea + QSVC"], CL.accent1],
];
ROB.forEach(([nome, r, cor], i) => {
  const x = M + i * (LARG / 3);
  const w = LARG / 3 - 0.24;
  s.addShape(pres.ShapeType.roundRect, { x, y: 1.86, w, h: 2.5, rectRadius: 0.06,
    fill: { color: CL.lt2 }, line: { color: "E1E7EE", width: 1 }, objectName: "rob-" + i });
  s.addText(nome, { x: x + 0.28, y: 2.04, w: w - 0.56, h: 0.4, fontSize: 15, bold: true,
    color: CL.accent5, fontFace: THEME.headFontFace, isTextBox: true, margin: 0 });
  s.addText("RECALL — ANOMALIAS VISÍVEIS", { x: x + 0.28, y: 2.48, w: w - 0.56, h: 0.26,
    fontSize: 9, bold: true, color: "7A8896", charSpacing: 0.8, isTextBox: true, margin: 0 });
  s.addText(pct(r.recall_anomalias_visiveis), { x: x + 0.28, y: 2.7, w: w - 0.56, h: 0.5,
    fontSize: 22, bold: true, color: "5B6875", fontFace: THEME.headFontFace, isTextBox: true, margin: 0 });
  s.addText("RECALL — ANOMALIAS MASCARADAS", { x: x + 0.28, y: 3.24, w: w - 0.56, h: 0.26,
    fontSize: 9, bold: true, color: "7A8896", charSpacing: 0.8, isTextBox: true, margin: 0 });
  s.addText(pct(r.recall_anomalias_adversariais), { x: x + 0.28, y: 3.46, w: w - 0.56, h: 0.66,
    fontSize: 30, bold: true, color: cor, fontFace: THEME.headFontFace, isTextBox: true, margin: 0 });
});
s.addShape(pres.ShapeType.roundRect, { x: M, y: 4.62, w: LARG, h: 1.6, rectRadius: 0.06,
  fill: { color: CL.dk2 }, line: { width: 0 }, objectName: "faixa-robustez" });
s.addText([
  { text: "Quem determina a robustez é o janelamento, não o classificador.", options: { bold: true, color: "FFFFFF", fontSize: 18, breakLine: true, fontFace: THEME.headFontFace } },
  { text: `O quântico puro enxerga apenas a leitura instantânea e aprende o limiar: detecta ${pct(rob["Quântico puro: leitura instantânea + QSVC"].recall_anomalias_visiveis)} das anomalias visíveis e ${pct(rob["Quântico puro: leitura instantânea + QSVC"].recall_anomalias_adversariais)} das mascaradas. O híbrido, que enxerga a janela de ${MF.janela_min} minutos, recupera ${pct(rob["Híbrido: features clássicas + QSVC"].recall_anomalias_adversariais)}.`,
    options: { color: "BCCBDD", fontSize: 13.5 } },
], { x: M + 0.36, y: 4.62, w: LARG - 0.72, h: 1.6, isTextBox: true, margin: 0, valign: "middle",
  lineSpacingMultiple: 1.2 });
s.addNotes("Este é o slide que explica por que a arquitetura é híbrida e não puramente quântica.");

// 10 — custo e ruído
s = pres.addSlide({ masterName: "CLARO", sectionTitle: "Sprint 2 — validação" });
s.addText("Custo e ruído: o obstáculo não é onde se imagina", { placeholder: "title" });
stat(s, M, 1.3, LARG / 3 - 0.2, "Pior AUC sob ruído NISQ", num(NISQ_MIN),
  "despolarização e shots limitados", CL.accent3, "nisq");
stat(s, M + LARG / 3, 1.3, LARG / 3 - 0.2, "Treino com 5.321 amostras", `${num(P5000.Hibrido_QSVC_tempo_s, 1)} s`,
  `contra ${num(P5000.RandomForest_tempo_s, 2)} s do Random Forest`, CL.accent1, "escala");
stat(s, M + 2 * LARG / 3, 1.3, LARG / 3 - 0.2, "Execuções de circuito", "2,5 bilhões",
  "só para treinar uma matriz de kernel", CL.accent4, "orcamento");
s.addImage({ path: FIG("sprint2/figures/s2_ruido_nisq.png"), x: M, y: 3.34, w: 6.1, h: 3.53,
  objectName: "fig-nisq" });
s.addText([
  { text: "A qualidade dos qubits não é o problema.", options: { bold: true, color: CL.accent5, fontSize: 17, breakLine: true, fontFace: THEME.headFontFace } },
  { text: `Em toda a grade de despolarização e de shots avaliada, a AUC do modelo híbrido nunca desceu abaixo de ${num(NISQ_MIN)}.`, options: { color: "3A4654", fontSize: 14, breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "O problema é o orçamento de execuções.", options: { bold: true, color: CL.accent1, fontSize: 17, breakLine: true, fontFace: THEME.headFontFace } },
  { text: "Uma matriz de kernel de 1.578 amostras exige cerca de 1,24 milhão de avaliações de fidelidade. A 2.048 shots cada, são aproximadamente 2,5 bilhões de execuções de circuito — em fila pública compartilhada, é esse número que inviabiliza a migração para hardware real.",
    options: { color: "3A4654", fontSize: 14 } },
], { x: M + 6.4, y: 3.34, w: LARG - 6.4, h: 3.4, isTextBox: true, margin: 0, valign: "top",
  lineSpacingMultiple: 1.2 });
s.addNotes("Conclusão prática: não adianta esperar qubits melhores; o gargalo é o número de execuções.");

// 11 — Sprint 3 divisor
pres.addSection({ title: "Sprint 3 — produto" });
s = pres.addSlide({ masterName: "SECAO", sectionTitle: "Sprint 3 — produto" });
s.addText("Sprint 3 — o produto funcional", { placeholder: "title" });
s.addText("Serviço de inferência híbrida, API REST e o gêmeo digital — dentro do orçamento de latência de um sistema real.",
  { placeholder: "body" });

// 12 — resultado operacional
s = pres.addSlide({ masterName: "CLARO", sectionTitle: "Sprint 3 — produto" });
s.addText("O produto funciona — e cabe no orçamento", { placeholder: "title" });
stat(s, M, 1.3, 2.86, "Latência · modo quântico", `${num(MODO.quantico.latencia_media_ms, 1)} ms`,
  `p95 de ${num(MODO.quantico.latencia_p95_ms, 1)} ms`, CL.accent1, "lat-q");
stat(s, M + 3.0, 1.3, 2.86, "Latência · modo clássico", `${num(MODO.classico.latencia_media_ms, 1)} ms`,
  `p95 de ${num(MODO.classico.latencia_p95_ms, 1)} ms`, CL.accent2, "lat-c");
stat(s, M + 6.0, 1.3, 2.86, "Ativos por núcleo", mil(MODO.quantico.ativos_suportados_por_no),
  "no modo quântico, a 1 leitura/min", CL.accent3, "ativos");
stat(s, M + 9.0, 1.3, 2.86, "Ganho da otimização", "175×",
  "de 12 s para dezenas de milissegundos", CL.accent4, "ganho");
s.addImage({ path: FIG("sprint3/figures/s3_dashboard_critico.png"), x: M, y: 3.34, w: 3.0, h: 3.46,
  objectName: "fig-painel" });
cartao(s, M + 3.3, 3.34, (LARG - 3.3) / 2 - 0.16, 1.62, 1, "Quatro modos de inferência",
  "Clássico, quântico (QSVC híbrido), variacional e automático — com queda para o clássico se o quântico falhar ou estourar o orçamento.",
  CL.accent2, "s3-modos");
cartao(s, M + 3.3 + (LARG - 3.3) / 2 + 0.16, 3.34, (LARG - 3.3) / 2 - 0.16, 1.62, 2, "Rastreabilidade por inferência",
  "Identificador único, hash da entrada, modelo responsável por cada cenário e versão dos modelos, persistidos a cada diagnóstico.",
  CL.accent3, "s3-rastro");
s.addShape(pres.ShapeType.roundRect, { x: M + 3.3, y: 5.18, w: LARG - 3.3, h: 1.62, rectRadius: 0.06,
  fill: { color: CL.lt2 }, line: { color: "E1E7EE", width: 1 }, objectName: "faixa-s3" });
s.addText([
  { text: "O que isso compra para o cliente.  ", options: { bold: true, color: CL.accent5 } },
  { text: "Mesmo sem vantagem de acurácia, a inferência quântica simulada cabe com folga em um sistema que monitora por minuto. Isso torna possível rodar o modo quântico em paralelo ao clássico, sem risco para a operação.",
    options: { color: "3A4654" } },
], { x: M + 3.62, y: 5.18, w: LARG - 3.94, h: 1.62, fontSize: 14, isTextBox: true, margin: 0,
  valign: "middle", lineSpacingMultiple: 1.2 });
s.addNotes("A otimização de cache de statevectors foi o que viabilizou o produto: sem ela, 12 s por diagnóstico.");

// 13 — evolução pós-Sprint 3
pres.addSection({ title: "Evolução e fechamento" });
s = pres.addSlide({ masterName: "CLARO", sectionTitle: "Evolução e fechamento" });
s.addText("O que avançou depois do Sprint 3", { placeholder: "title" });
s.addImage({ path: FIG("sprint4/figures/s4_replica_publicada.png"), x: M, y: 1.3, w: 6.3, h: 5.31,
  objectName: "fig-replica" });
const AVANCOS = [
  ["Transporte desacoplado", "Camada fonte_dados.py: o painel fala com o serviço por HTTP ou instancia o motor no próprio processo. Mesmo diagnóstico nos dois modos.", CL.accent2],
  ["Produto publicado", `Repositório público e aplicativo no ar. Na plataforma, o instante 970 devolve os mesmos valores medidos em laboratório.`, CL.accent1],
  ["Evidência navegável", `${REPL.n_respostas} respostas gravadas do serviço real — ${REPL.n_instantes} instantes × 3 motores de inferência, com a verdade de referência ao lado da predição.`, CL.accent3],
];
AVANCOS.forEach(([t, d, cor], i) => {
  const y = 1.3 + i * 1.8;
  cartao(s, M + 6.6, y, LARG - 6.6, 1.62, i + 1, t, d, cor, "avanco-" + i);
});
s.addText(`Concordância com a verdade de referência: anomalia ${num(CONC.quantico.anomalia_pct, 1)}% (quântico) e ${num(CONC.classico.anomalia_pct, 1)}% (clássico); urgência ${num(CONC.quantico.urgencia_pct, 1)}% e ${num(CONC.classico.urgencia_pct, 1)}%.`,
  { x: M + 6.6, y: 6.7, w: LARG - 6.6, h: 0.5, fontSize: 11.5, italic: true, color: "5B6875",
    isTextBox: true, margin: 0 });
s.addNotes("Nenhum desses avanços mudou um modelo: todos atacaram a distância entre funcionar aqui e alguém conseguir verificar.");

// 14 — pendências
s = pres.addSlide({ masterName: "CLARO", sectionTitle: "Evolução e fechamento" });
s.addText("O que ficou de fora — e por quê", { placeholder: "title" });
const ALTAS = PEND.pendencias.filter((p) => p.peso === "alta");
ALTAS.forEach((p, i) => {
  const x = M + i * (LARG / 3);
  const w = LARG / 3 - 0.24;
  s.addShape(pres.ShapeType.roundRect, { x, y: 1.26, w, h: 3.4, rectRadius: 0.06,
    fill: { color: C.background1 }, line: { color: "DCE4EE", width: 1 }, objectName: "pend-" + i });
  s.addText("IMPACTO ALTO", { x: x + 0.26, y: 1.46, w: w - 0.52, h: 0.26, fontSize: 9, bold: true,
    color: CL.accent1, charSpacing: 1, isTextBox: true, margin: 0 });
  s.addText(p.item, { x: x + 0.26, y: 1.74, w: w - 0.52, h: 0.76, fontSize: 15, bold: true,
    color: CL.accent5, fontFace: THEME.headFontFace, isTextBox: true, margin: 0,
    lineSpacingMultiple: 1.05 });
  s.addText("POR QUE NÃO FOI FEITO", { x: x + 0.26, y: 2.56, w: w - 0.52, h: 0.24, fontSize: 8.5,
    bold: true, color: "7A8896", charSpacing: 0.8, isTextBox: true, margin: 0 });
  s.addText(p.justificativa.split(". ").slice(0, 2).join(". ").replace(/\.*$/, "") + ".",
    { x: x + 0.26, y: 2.8, w: w - 0.52, h: 1.72, fontSize: 11.5, color: "3A4654", isTextBox: true,
      margin: 0, valign: "top", lineSpacingMultiple: 1.15 });
});
s.addShape(pres.ShapeType.roundRect, { x: M, y: 4.84, w: LARG, h: 1.84, rectRadius: 0.06,
  fill: { color: CL.lt2 }, line: { color: "E1E7EE", width: 1 }, objectName: "faixa-pend" });
s.addText("O QUE FOI FEITO NO LUGAR", { x: M + 0.36, y: 5.04, w: LARG - 0.72, h: 0.3, fontSize: 10,
  bold: true, color: "7A8896", charSpacing: 1.1, isTextBox: true, margin: 0 });
s.addText([
  { text: "Sem QPU, o regime NISQ foi modelado sobre o kernel e o kernel foi validado nos dois backends do Qiskit Aer. ", options: {} },
  { text: "Sem telemetria real, o protocolo de avaliação foi endurecido: o hold-out por ciclo derrubou a AUC de " + num(INFO.auc_particao_aleatoria) + " para " + num(INFO.auc_holdout_por_ciclo) + " e expôs o vazamento temporal que uma partição aleatória esconderia. ", options: {} },
  { text: "Sem endurecimento de produção, o serviço já registra identificador, hash e versão a cada inferência — a base sobre a qual os controles seriam construídos.", options: {} },
], { x: M + 0.36, y: 5.32, w: LARG - 0.72, h: 1.3, fontSize: 13, color: "3A4654", isTextBox: true,
  margin: 0, valign: "top", lineSpacingMultiple: 1.2 });
s.addNotes("As outras cinco pendências, de impacto médio e baixo, estão na seção 5 da documentação final.");

// 15 — conclusão
s = pres.addSlide({ masterName: "ESCURO", sectionTitle: "Evolução e fechamento" });
s.addText("A resposta, em duas partes", { x: M, y: 0.72, w: LARG, h: 0.8, fontSize: 34, bold: true,
  color: "FFFFFF", fontFace: THEME.headFontFace, isTextBox: true, margin: 0 });
s.addShape(pres.ShapeType.roundRect, { x: M, y: 1.76, w: LARG / 2 - 0.2, h: 2.5, rectRadius: 0.06,
  fill: { color: "16304F" }, line: { width: 0 }, objectName: "concl-a" });
s.addText("NÃO HÁ VANTAGEM DE DESEMPENHO", { x: M + 0.36, y: 2.0, w: LARG / 2 - 0.92, h: 0.32,
  fontSize: 10.5, bold: true, color: CL.accent1, charSpacing: 1.1, isTextBox: true, margin: 0 });
s.addText(`Em nenhum dos dois cenários, em nenhuma das três sprints, um modelo quântico superou o melhor clássico. No Cenário 1 chegou perto — AUC ${num(R1.cenario1.quantico.auc_roc)} contra ${num(R1.cenario1.classico.auc_roc)} —, e essa aproximação não sobreviveu ao teste adversarial. No Cenário 2 a distância nunca foi pequena.`,
  { x: M + 0.36, y: 2.4, w: LARG / 2 - 0.92, h: 1.7, fontSize: 13.5, color: "D5DFEC",
    isTextBox: true, margin: 0, valign: "top", lineSpacingMultiple: 1.2 });
s.addShape(pres.ShapeType.roundRect, { x: M + LARG / 2 + 0.2, y: 1.76, w: LARG / 2 - 0.2, h: 2.5,
  rectRadius: 0.06, fill: { color: "16304F" }, line: { width: 0 }, objectName: "concl-b" });
s.addText("HÁ VIABILIDADE DE INTEGRAÇÃO", { x: M + LARG / 2 + 0.56, y: 2.0, w: LARG / 2 - 0.92, h: 0.32,
  fontSize: 10.5, bold: true, color: CL.accent3, charSpacing: 1.1, isTextBox: true, margin: 0 });
s.addText(`O serviço entrega diagnósticos no modo quântico em ${num(MODO.quantico.latencia_media_ms, 1)} ms, sustentando ${mil(MODO.quantico.ativos_suportados_por_no)} ativos por núcleo. A arquitetura híbrida recupera ${num((c2hib.f1_macro - c2qp.f1_macro) * 100, 1)} pontos de F1 macro sobre o quântico puro no Cenário 2 — é o que torna o caminho defensável.`,
  { x: M + LARG / 2 + 0.56, y: 2.4, w: LARG / 2 - 0.92, h: 1.7, fontSize: 13.5, color: "D5DFEC",
    isTextBox: true, margin: 0, valign: "top", lineSpacingMultiple: 1.2 });
s.addShape(pres.ShapeType.roundRect, { x: M, y: 4.52, w: LARG, h: 1.5, rectRadius: 0.06,
  fill: { color: CL.accent1 }, line: { width: 0 }, objectName: "recomendacao" });
s.addText([
  { text: "Recomendação ao cliente: adotar a arquitetura, não o modelo.", options: { bold: true, fontSize: 20, color: "FFFFFF", breakLine: true, fontFace: THEME.headFontFace } },
  { text: "Rodar o modo quântico em shadow mode, ao lado do clássico que decide, custa pouco — o serviço já suporta os dois — e constrói a base de comparação que permitirá decidir quando o hardware amadurecer.",
    options: { fontSize: 13.5, color: "FBE3EC" } },
], { x: M + 0.4, y: 4.52, w: LARG - 0.8, h: 1.5, isTextBox: true, margin: 0, valign: "middle",
  lineSpacingMultiple: 1.2 });
s.addText(`E um resultado metodológico transferível: a faixa de codificação angular move a AUC do QSVC entre ${num(AUC_MIN)} e ${num(AUC_MAX)}. Qualquer comparação que não calibre esse hiperparâmetro mede a calibração, não a tecnologia.`,
  { x: M, y: 6.22, w: LARG, h: 0.7, fontSize: 13, italic: true, color: "A8BBD2", isTextBox: true,
    margin: 0, lineSpacingMultiple: 1.15 });
s.addNotes("Fechar com a recomendação: shadow mode. É acionável e não pede nenhuma aposta do cliente.");

// 16 — encerramento
s = pres.addSlide({ masterName: "ESCURO", sectionTitle: "Evolução e fechamento" });
s.addText("Obrigado", { x: M, y: 2.5, w: LARG, h: 1.0, fontSize: 44, bold: true, color: "FFFFFF",
  fontFace: THEME.headFontFace, isTextBox: true, margin: 0 });
s.addText([
  { text: "Produto publicado", options: { bold: true, color: "8EA3BE", fontSize: 12, breakLine: true } },
  { text: "forzy-digital-twin.streamlit.app", options: { color: "FFFFFF", fontSize: 16, breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "Repositório do projeto", options: { bold: true, color: "8EA3BE", fontSize: 12, breakLine: true } },
  { text: "github.com/guialmeida2702/forzy-computacao-quantica", options: { color: "FFFFFF", fontSize: 14, breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "Repositório do produto", options: { bold: true, color: "8EA3BE", fontSize: 12, breakLine: true } },
  { text: "github.com/guialmeida2702/forzy-digital-twin", options: { color: "FFFFFF", fontSize: 14 } },
], { x: M, y: 4.0, w: 7.0, h: 2.0, isTextBox: true, margin: 0, valign: "top", lineSpacingMultiple: 1.1 });
s.addText([
  { text: "Documentação final e relatórios das três sprints", options: { bold: true, color: "8EA3BE", fontSize: 12, breakLine: true } },
  { text: "4 documentos · 103 páginas · todo número lido dos arquivos de resultados", options: { color: "D5DFEC", fontSize: 14, breakLine: true } },
  { text: " ", options: { fontSize: 10, breakLine: true } },
  { text: "Guilherme Almeida · RM 563972 · Turma 2TIAPY", options: { color: "FFFFFF", fontSize: 14 } },
], { x: W - M - 6.2, y: 4.0, w: 6.2, h: 2.0, align: "right", isTextBox: true, margin: 0,
  valign: "top", lineSpacingMultiple: 1.1 });
s.addNotes("Perguntas. O aplicativo pode ser aberto ao vivo durante a arguição.");

// ---------------------------------------------------------------- escrita
const SAIDA = path.join(BASE, "relatorios",
  "APRESENTACAO_FINAL_FORZY_CQ_2TIAPY_FORZY_QUANTUM.pptx");
(async () => {
  await pres.writeFile({ fileName: SAIDA });
  await applyTheme(SAIDA, THEME);
  console.log("deck gerado:", SAIDA);
})();
