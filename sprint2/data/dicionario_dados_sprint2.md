# Dicionário de dados - Sprint 2 (FORZY)

| Variável | Tipo | Unidade | Faixa esperada | Descrição |
|---|---|---|---|---|
| `timestamp` | data/hora | - | 2026-04-06 06:00 → +6.000 min | Instante da leitura (1 leitura/min). |
| `ciclo` | int | - | 1 - 8 | Identificador do ciclo de produção (partida → operação → parada programada). |
| `tensao_V` | float | V | 210 - 228 | Tensão eficaz de alimentação (nominal 220 V). |
| `corrente_A` | float | A | 0,2 - 34 | Corrente eficaz de linha (com ruído gaussiano de SNR 10-30 dB). |
| `temperatura_C` | float | °C | 28 - 105 | Temperatura da carcaça (PT100), com inércia térmica, ruído e deriva de offset. |
| `rotacao_RPM` | float | RPM | 0 - 1800 | Rotação do eixo (4 polos / 60 Hz). |
| `vibracao_mm_s` | float | mm/s | 0,05 - 11 | Vibração RMS ISO 10816, com ruído e deriva de ganho do acelerômetro. |
| `pressao_bar` | float | bar | 0,1 - 6,5 | Pressão do circuito de lubrificação/refrigeração. Cai com desgaste e falha de refrigeração. |
| `eficiencia_pct` | float | % | 40 - 96 | Eficiência energética instantânea (Pmec/Pelétrica). Zero durante a parada. |
| `thd_tensao_pct` | float | % | 0,3 - 12 | Distorção harmônica total de tensão. Cresce com desbalanceamento e sobrecarga. |
| `corrente_partida_A` | float | A | 110 - 165 | Pico de corrente de partida (inrush) do ciclo; cresce com o desgaste acumulado. |
| `regime` | categórico | - | normal | degradacao | sobrecarga | superaquecimento | multivariada | partida | parada_programada | Regime gerador. Metadado de rastreabilidade — não é usado como variável de entrada. |
| `snr_db` | float | dB | 10 - 30 | Relação sinal-ruído aplicada ao bloco de 200 min (temperatura, corrente e vibração). |
| `adversarial` | int | - | 0 | 1 | 1 = anomalia mascarada por ruído (assinatura atenuada até se assemelhar à operação normal). |
| `drift_ganho_vibracao` | float | - | 1,00 - 1,05 | Fator de deriva de ganho do acelerômetro: coeficiente de 12% por período, com recalibração nos ciclos 4 e 7 (deriva efetiva máxima de 4,4%). |
| `drift_offset_temperatura_C` | float | °C | 0 - 2,5 | Deriva de offset acumulada do sensor de temperatura. |
| `indice_condicao` | float | - | 0 - 1,3 | Severidade física real usada para rotular. Metadado — não é usado como variável de entrada. |
| `label_anomalia` | int | - | 0 | 1 | Cenário 1: 0 = normal; 1 = anomalia. |
| `classe_manutencao` | categórico | - | normal | alerta | critico | Cenário 2: urgência de manutenção. |
