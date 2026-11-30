# Dicionário de dados - Sprint 1 (FORZY)

| Variável | Tipo | Unidade | Faixa esperada | Descrição |
|---|---|---|---|---|
| `timestamp` | data/hora (ISO 8601) | - | 2026-03-02 06:00 a 2026-03-03 06:59 | Instante da leitura; amostragem de 1 leitura por minuto. |
| `tensao_V` | float | V | 212 - 228 | Tensão eficaz de alimentação da linha (nominal 220 V). Cai levemente sob aumento de carga. |
| `corrente_A` | float | A | 0,2 - 33 | Corrente eficaz de linha. Proporcional ao fator de carga; cresce com o atrito por desgaste. |
| `temperatura_C` | float | °C | 28 - 100 | Temperatura da carcaça medida por PT100. Possui inércia térmica (tau ≈ 12 min). |
| `rotacao_RPM` | float | RPM | 0 - 1800 | Rotação do eixo (motor de 4 polos, 60 Hz, síncrono 1.800 RPM). Cai com carga e desgaste. |
| `vibracao_mm_s` | float | mm/s | 0,03 - 9,5 | Velocidade de vibração RMS conforme ISO 10816 (< 2,8 boa; 4,5-7,1 alerta; > 7,1 inaceitável). Valores abaixo de 0,2 correspondem a paradas. |
| `regime` | categórico | - | normal | degradacao | sobrecarga | superaquecimento | parada | Regime gerador do registro. Metadado de rastreabilidade — não é usado como variável de entrada. |
| `label_anomalia` | int | - | 0 | 1 | Cenário 1: 0 = operação normal; 1 = anomalia (sobrecarga, superaquecimento ou desgaste severo). |
| `classe_manutencao` | categórico | - | normal | alerta | critico | Cenário 2: urgência de intervenção de manutenção. |
