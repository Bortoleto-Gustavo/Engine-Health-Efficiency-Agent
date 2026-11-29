# AI-Powered Engine Health & Efficiency Agent (FSAE)

Agente de Machine Learning em Python que, a partir da telemetria do motor, (1) classifica o estado
(Normal / Atenção / Crítico / Emergência), estima o risco de condição crítica nos próximos 5 s e
recomenda **continuar, monitorar, reduzir carga, parar ou desligar**, e (2) estima a **eficiência**
(BTE, consumo, desvio de desempenho) considerando dados gerais do carro.
Implementa o plano do PDF "Fluxo Projeto Agente Motor" (etapas 1-10, MVPs 1-4).

> **Tudo aqui roda com dados FALSOS** gerados por um simulador fisicamente coerente. Limites, faixas e
> métricas valem para o motor simulado. Com o motor real: troque os CSVs por logs reais, recalibre
> `config/settings.py` (limites duros) e retreine.

## Início rápido
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py all            # gera dados, treina, agente lê data/incoming, avalia, gráficos (~2-3 min)
python main.py serve          # dashboard: http://127.0.0.1:8000
```
`python main.py all --quick` roda uma versão reduzida (~30 s). Testes: `pytest` (o e2e precisa do `all` antes).

## Comandos
| Comando | O que faz |
|---|---|
| `generate` | Dados falsos: bancada, pista e testes controlados (treino/val/teste por sessão) + 4 sessões inéditas em `data/incoming/` |
| `train` | Limpeza → features → baseline contextual → Isolation Forest → classificador de saúde (0-3) → preditor de risco (5 s) → modelos de eficiência |
| `agent` | **O agente lê automaticamente todo CSV novo de `data/incoming/`**. Com `--watch` fica monitorando a pasta |
| `live --fault oil_leak` | Simulador **ao vivo** alimentando o agente amostra a amostra (`process_sample`); grava o CSV em `data/incoming/` ao final. Falhas: `oil_leak overheat fuel_pump lean_mix alternator none` |
| `evaluate` | Antecedência de detecção, falsos alarmes e estabilidade nas sessões de teste + demos |
| `report` | PNGs em `outputs/reports/` |
| `serve` | Dashboard (Engine Health, Efficiency Analysis, Race Context, AI Decision Log) |

Para testar com seus próprios dados: coloque um CSV com as colunas de `config/settings.py::SENSOR_COLS`
(colunas ausentes viram NaN) em `data/incoming/` e rode `python main.py agent`.

## Dados sintéticos
- `data/raw/{dyno,track,controlled_tests}/*.csv`: sensores (RPM, TPS, MAP, temperaturas, pressões, lambda, bateria,
  injeção, aceleração, marcha, velocidade, volta, torque só na bancada...), 20 Hz.
- `data/labeled/*_labels.csv`: rótulos para o supervisionado: `label_health_class` (0-3), `label_critical_5s`
  (evento crítico em [t, t+5 s]), tipo/progresso da falha, `label_sensor_fault`, `label_bte_true`.
- Falhas progressivas: vazamento de óleo, superaquecimento, bomba de combustível fraca, mistura pobre, alternador.
  Testes controlados têm falhas limitadas (nunca chegam ao crítico, "sem falhas destrutivas").
- Artefatos reais de aquisição: dropouts, picos, jitter e duplicatas de timestamp, temperaturas a 10 Hz,
  ambiente/unidade variando entre sessões (evita confundir calor ambiente com falha).
- O agente **nunca vê os rótulos**; eles só servem para treino e avaliação.

## Arquitetura (mapa PDF → código)
| Etapa do PDF | Código |
|---|---|
| 1 Decisões do agente / 2 Arquitetura | `src/decision_agent/agent.py`, este README |
| 3-4 Aquisição e dataset | `src/acquisition/` (simulador, gerador, loader/watch/replay) |
| 5 Tratamento | `src/preprocessing/cleaning.py` (inválidos, picos, ausentes ≤5 amostras, sincronização, motor desligado, relatório) |
| 6 Features | `src/features/engineering.py` (instantâneas, temporais 1/3/5/10 s, **contextualizadas** por baseline aprendido em dados normais) |
| 7A Saúde | `src/models/anomaly.py` (Isolation Forest), `risk.py` (classes 0-3 + P(crítico em 5 s)) |
| 7B Eficiência | `src/models/efficiency.py` (BTE treinada na bancada e aplicada na pista, consumo, desempenho esperado, resumo por volta) |
| 8 Agente híbrido | `agent.py`: camada 1 limites duros, camada 2 avaliação, camada 3 decisão com persistência + histerese |
| 9 Validação | split por sessão, `training.py`, `evaluate.py` |
| 10 Python/pickles/SQLite | `models/*.pkl` + `metadata.json` (versão do dataset, features, thresholds), `outputs/engine_ai.db` |
| Dashboard / tempo real | `src/dashboard/`, `process_sample()` (ML a 5 Hz, limites duros a 20 Hz) |

Eficiência: BTE real exige torque e vazão de combustível; por isso `bte_est` é treinada onde há torque (bancada)
e **estimada** na pista. Os indicadores são operacionais/comparativos, não medição direta.

## Resultados de referência (seed 42, dados sintéticos)
Ver `outputs/metrics.json` e `outputs/agent_eval.json` após rodar. Na execução de referência: 7 de 8 eventos críticos
das sessões de teste/demos foram antecipados no estado Crítico (mediana ≈ 8 s; o 8º só em Atenção, ≈ 7 s antes) e todos os 8 em Atenção (mediana ≈ 15 s); AP do risco ≈ 0,95 no
teste; BTE bancada R² ≈ 0,96, consumo R² ≈ 0,999. Limitações observadas: falhas rápidas (rampa curta) são detectadas
com pouca antecedência; sessões de bancada geram alguns alertas de Atenção; testes controlados com falha real podem
virar Crítico (correto para o agente, mas conta como "falso" no rótulo).

## Segurança (importante)
Em carro real o ML **não** deve ser o único responsável por desligar o motor. Use-o como recomendação/monitoramento e
mantenha proteções determinísticas e hardware independentes. Falha de comunicação/sensor/modelo não pode impedir uma
proteção. Os `LIMIT_VALUES` são ilustrativos e devem ser definidos pela engenharia e pelo regulamento.
Em produção, porte a limpeza em `process_sample` para uma versão incremental (hoje reprocessa um buffer de 13 s, ~20 ms/amostra).

## Estrutura
```
main.py  config/settings.py  requirements.txt
data/{raw,processed,labeled,datasets,incoming}  models/  outputs/
notebooks/ (01 exploratória, 02 features, 03 saúde, 04 eficiência)
src/{acquisition,preprocessing,features,models,decision_agent,dashboard}  tests/
```
