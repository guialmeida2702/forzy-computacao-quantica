#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Sincroniza esta pasta com o repositorio ja publicado
#   https://github.com/guialmeida2702/forzy-computacao-quantica
#
# Uso:  bash subir_no_github.sh
#
# Na primeira vez o script inicializa o repositorio local, registra o commit e
# liga a pasta ao repositorio; depois disso, basta rodar de novo para enviar as
# alteracoes. Precisa de git autenticado.
# ---------------------------------------------------------------------------
set -euo pipefail

USUARIO="guialmeida2702"
REPO="forzy-computacao-quantica"
DESCRICAO="Challenge FORZY — Computação Quântica e IA: aprendizado de máquina quântico aplicado à manutenção preditiva de um motor industrial. Quatro sprints, do POC ao produto publicado."

cd "$(dirname "$0")"

if [ ! -f README.md ] || [ ! -d sprint1 ]; then
  echo "ERRO: rode este script de dentro da pasta do projeto (a que tem README.md e sprint1/)."
  exit 1
fi

# 1. repositório local --------------------------------------------------------
if [ ! -d .git ]; then
  echo "==> inicializando o repositório local"
  git init -q -b main
fi

git add -A
if git diff --cached --quiet 2>/dev/null && git rev-parse HEAD >/dev/null 2>&1; then
  echo "==> nada novo para registrar"
else
  echo "==> registrando o commit"
  git commit -q -m "Challenge FORZY - Computacao Quantica e IA: projeto completo das 4 sprints

Aprendizado de maquina quantico aplicado a manutencao preditiva de um motor
industrial, do POC ao produto publicado e a documentacao final.

- sprint1: prova de conceito (QSVC e VQC contra SVM-RBF e Random Forest)
- sprint2: validacao com ruido, deriva e anomalias adversariais; arquitetura hibrida
- sprint3: servico de inferencia, API REST e painel do gemeo digital
- sprint4: documentacao final, apresentacao e repositorio organizado

Todos os numeros dos quatro documentos sao lidos dos arquivos de resultados.
Semente 42 em toda a trilha; datasets bit-identicos entre execucoes."
fi

# 2. repositório remoto -------------------------------------------------------
if ! git remote get-url origin >/dev/null 2>&1; then
  if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
    echo "==> ligando esta pasta ao repositório $USUARIO/$REPO"
    git remote add origin "https://github.com/$USUARIO/$REPO.git"
  else
    echo
    echo "O GitHub CLI (gh) não está instalado ou não está autenticado."
    echo "Ligue esta pasta ao repositório à mão e rode de novo:"
    echo
    echo "    git remote add origin https://github.com/$USUARIO/$REPO.git"
    echo
    exit 1
  fi
fi

# 3. push ---------------------------------------------------------------------
echo "==> enviando (pode levar um minuto: são cerca de 40 MB)"
git push -u origin main

echo
echo "Pronto. O projeto está em https://github.com/$USUARIO/$REPO"
echo
echo "O README.md e a Documentação Final já apontam para esse endereço."
echo "     e depois:  cd relatorios && python3 gerar_documentacao_final.py"
