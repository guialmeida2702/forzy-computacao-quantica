# -*- coding: utf-8 -*-
"""
FORZY / Sprint 3 — etapa clássica do pipeline híbrido.

Este arquivo é apenas um reexport do módulo compartilhado `forzy_qml.features`,
o MESMO importado pelos scripts de treinamento do Sprint 2. Não há reimplementação:
treino e inferência executam literalmente o mesmo código, e os pipelines
serializados referenciam este módulo.
"""
import os, sys

_RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _RAIZ not in sys.path:
    sys.path.insert(0, _RAIZ)

from forzy_qml.features import (  # noqa: E402,F401
    ExtratorFeaturesClassicas, extrair_features, montar_janela,
    SENSORES, DESCRITORES, JANELA_PADRAO,
)

__all__ = ["ExtratorFeaturesClassicas", "extrair_features", "montar_janela",
           "SENSORES", "DESCRITORES", "JANELA_PADRAO"]
