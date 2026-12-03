# SRE Monitoring

Projeto mantido por [DioPassos](https://github.com/diopassos).

Este projeto usa CSVs exportados do Dynatrace Playground para estimar, com um
ensemble Random Forest, um score experimental de risco de violação do SLO nos
próximos 60 minutos e publica o resultado para Prometheus/Grafana.

## Piloto Dynatrace: risco relacionado ao SLO

O objetivo definido para o piloto é disponibilidade de pelo menos 99% em uma
janela de 30 minutos. O histórico atual tem 1.000 pontos alinhados a cada cinco
minutos, de 29/11/2026 a 02/12/2026. Não há janelas com mais de 1% de falhas; a
maior taxa observada em uma janela móvel de 30 minutos é aproximadamente
0,048%. Os seis eventos AVAILABILITY desse período têm causa em
`astroshop-payment` e não listam `astroshop-cart` como entidade afetada, então
não são usados como exemplos de falha do serviço cart.

O rótulo positivo é uma taxa de falhas acima de 1% nas próximas doze amostras
(60 min) **ou** um evento Dynatrace `AVAILABILITY`/`ERROR` que se sobreponha
àquela janela e mencione `astroshop-cart` nas entidades raiz/afetadas. Com os
arquivos atuais, não há rótulos positivos reais para esse serviço: zero
violações medidas e zero eventos correspondentes.
Eventos `SLOWDOWN` não entram como rótulos porque ainda não foi definido um
limite de latência para o SLO.

Para permitir testar o fluxo sem inventar dados dentro dos arquivos originais,
o treino acrescenta por padrão 60 exemplos positivos sintéticos: pressão de
CPU, pressão de memória e precursores de aumento de falhas. A classe positiva
assume que a taxa futura de falhas passará de 1%; nenhum valor futuro sintético
é apresentado como medição. Esses exemplos entram somente no treino. O
holdout cronológico usa dados históricos reais, mas como não contém rótulos
positivos do cart, só permite observar falsos alarmes e não mede a capacidade
de detectar violações. Os cenários são regras ilustrativas, não observações de
produção. Portanto, o score do Random Forest é **experimental e não calibrado**;
não representa uma probabilidade
confiável de quebra do SLO e não deve ser usado sozinho para decisões
operacionais.

O treino combina CPU/memória do workload `cart` com volume, falhas e latência
do serviço `astroshop-cart`. Os campos numéricos com formatação regional (por
exemplo, `15.704,10` e `1,13K`) são convertidos durante a leitura. Pontos com
métricas ausentes são excluídos, e os timestamps dos três arquivos precisam
estar alinhados.

### Treinar / atualizar o modelo

Coloque ou atualize estes arquivos na raiz do repositório:

- `CPU,memoria.csv`
- `erro,volume,latencia.csv`
- `eventos.csv`

Crie um ambiente isolado, instale as dependências de runtime e execute:

```bash
python3 -m venv --copies .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python mlops/run_pipeline.py
```

O artefato do classificador é salvo em
`mlops/models/slo_risk_model.pkl`; os detalhes do treino ficam em
`mlops/models/slo_model_info.json`. Os arquivos do modelo são locais e ignorados
pelo Git. Com os arquivos atuais, desativar sintéticos com
`--synthetic-positive-samples 0` fará o treino parar sem produzir modelo,
porque não há rótulos positivos reais. Também é possível passar caminhos e
entidades explicitamente:

```bash
.venv/bin/python mlops/src/train_slo.py --cpu "/caminho/CPU,memoria.csv" \
  --service-metrics "/caminho/erro,volume,latencia.csv" \
  --events "/caminho/eventos.csv" --workload cart --service astroshop-cart
```

### API e Grafana

Inicie a API depois do treino:

```bash
.venv/bin/uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Envie as métricas atuais ao endpoint `POST /predict-slo` (valores numéricos em
unidades-base; latências em microssegundos). A API aceita uma observação
equivalente a um ponto de cinco minutos:

```bash
curl -X POST http://localhost:8000/predict-slo \
  -H 'Content-Type: application/json' \
  -d '{
    "service_name": "astroshop-cart",
    "cpu_usage_m": 39.63,
    "cpu_requests_m": 150.0,
    "cpu_throttled_mcores": 0.0,
    "mem_usage_bytes": 378793984,
    "mem_limits_bytes": 2684354560,
    "total_requests_5m": 1130,
    "failures": 0,
    "rt_p95_us": 15704.10,
    "rt_p99_us": 37350.85
  }'
```

A resposta informa o score percentual, o horizonte, a taxa de falhas observada
nos cinco minutos enviados e deixa explícito que o score não é uma probabilidade
calibrada. O dashboard `deploy/grafana-dashboard.json` mostra uma tabela de
serviços e seus scores para os próximos 60 minutos, além do histórico de
observações enviadas.

#### Subir Prometheus e Grafana localmente com Docker

Com a API em execução, abra dois terminais na raiz do projeto. O Prometheus
usa `deploy/prometheus-local.yml` para coletar a API; a rede do host permite
que o container alcance a API local. Os serviços ficam acessíveis apenas na
máquina local:

```bash
docker run --rm --name sre-monitoring-prometheus --network host \
  -v "$PWD/deploy/prometheus-local.yml:/etc/prometheus/prometheus.yml:ro" \
  prom/prometheus:v2.55.1 \
  --config.file=/etc/prometheus/prometheus.yml \
  --web.listen-address=127.0.0.1:9090
```

```bash
docker run --rm --name sre-monitoring-grafana --network host \
  -e GF_SERVER_HTTP_ADDR=127.0.0.1 \
  -v sre-monitoring-grafana-data:/var/lib/grafana \
  -v "$PWD/deploy/grafana/provisioning:/etc/grafana/provisioning:ro" \
  -v "$PWD/deploy/grafana/provisioned-dashboards:/etc/grafana/provisioned-dashboards:ro" \
  grafana/grafana:11.5.2
```

Acesse [http://localhost:3000](http://localhost:3000). A fonte Prometheus e o
dashboard SRE Monitoring são provisionados automaticamente. Abra **Dashboards >
Browse** e selecione **SRE Monitoring - Dynatrace Playground - Risco de SLO**.
Uma linha inicial sintética é gerada apenas para visualização, identificada na
tabela como `demo_synthetic`; ela não é uma medição do Dynatrace Playground.
Envie observações a `POST /predict-slo` para atualizar a tabela com os dados
informados e gerar uma série temporal.

Encerre cada serviço com `Ctrl+C` no terminal correspondente. O volume Docker
`sre-monitoring-grafana-data` preserva a configuração do Grafana entre
execuções.

Sem o arquivo do modelo SLO, a API inicia, mas `/predict-slo` responde 503.
