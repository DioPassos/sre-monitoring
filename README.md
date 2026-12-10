# SRE Monitoring

Projeto mantido por [DioPassos](https://github.com/diopassos).

Este projeto usa CSVs exportados do Dynatrace Playground para estimar, com um
ensemble XGBoost, um score experimental de risco de violação do SLO nos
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
produção. Portanto, o score do XGBoost é **experimental e não calibrado**;
não representa uma probabilidade
confiável de quebra do SLO e não deve ser usado sozinho para decisões
operacionais.

O treino combina CPU/memória do workload `cart` com volume, falhas e latência
do serviço `astroshop-cart`. Os campos numéricos com formatação regional (por
exemplo, `15.704,10` e `1,13K`) são convertidos durante a leitura. Pontos com
métricas ausentes são excluídos, e os timestamps dos três arquivos precisam
estar alinhados.

## Piloto Dynatrace API: SLO do namespace astroshop

O novo piloto de coleta usa o SLI de entrada do serviço `astroshop-frontend`
(`SERVICE-39720C1E0047A5C0`), dentro do namespace `astroshop`. O SLO acordado é
99,95% em janela móvel de 30 dias. A taxa de falhas de cada bucket de cinco
minutos é `erros 5xx / requisições`; um bucket acima de 0,05% é marcado como
violação. Outros serviços do namespace não são somados ao SLI para evitar
contar a mesma transação em vários microsserviços.

Configure `DT_BASE_URL` com o domínio `.live.dynatrace.com` e `DT_API_TOKEN`
com um token de leitura que tenha `metrics.read`; para coletar problemas, o
token também precisa de `problems.read`. O token deve ficar apenas no ambiente
local. Para consultar o histórico:

```bash
export DT_BASE_URL="https://wkf10640.live.dynatrace.com"
read -s -p "Dynatrace token: " DT_API_TOKEN
echo
export DT_API_TOKEN
./.venv/bin/python integrations/collect_slo_history.py
```

O coletor grava dois CSVs locais, ambos ignorados pelo Git:

- `data/dynatrace/astroshop_frontend_sli_30d_hourly.csv`: série horária usada
  para calcular a taxa e o consumo do error budget dos 30 dias.
- `data/dynatrace/astroshop_frontend_sli_5m_available.csv`: série de cinco
  minutos disponível na retenção de alta resolução do tenant. A coleta para
  quando o Dynatrace retorna resolução horária para um período mais antigo.

O CSV de cinco minutos contém rótulos exploratórios: três ou mais buckets
violados nos próximos 60 minutos e, separadamente, ao menos uma janela de uma
hora com três ou mais buckets violados nos próximos 180 minutos. Esses rótulos
indicam risco de degradação/burn; não significam, por si só, que o SLO móvel de
30 dias já foi perdido. A coleta não treina nem substitui o modelo CSV legado.

Para coletar as features Kubernetes do namespace alinhadas aos timestamps do
CSV de SLI, execute:

```bash
./.venv/bin/python integrations/collect_slo_features.py
```

O arquivo `data/dynatrace/astroshop_frontend_features_5m.csv` contém somas das
séries por timestamp e a quantidade de séries que contribuíram para cada soma.
Também coleta erros 4xx do `astroshop-frontend`, filtrados pelo ID do serviço.
Inclui p95/p99 de resposta do serviço em milissegundos e contagem de eventos
Kubernetes `CrashLoopBackOff` do tipo `Warning`, filtrados pelo namespace.
Buckets sem observações ficam vazios, não são preenchidos com zero. Pods são
filtrados para `Ready` e `Running`; métricas sem resolução 5m em algum trecho
são deixadas ausentes nesse trecho e reportadas no terminal. O coletor não
inclui rótulos futuros no CSV de features; a junção para treino deve usar
`timestamp_utc` e validar a cobertura antes de treinar.

Para coletar problemas Dynatrace do mesmo período e relacionados ao serviço:

```bash
./.venv/bin/python integrations/collect_slo_problems.py
```

O arquivo `data/dynatrace/astroshop_frontend_problems_30d.csv` mantém horários
em UTC e inclui problemas cujo ID de entidade afetada ou causa raiz corresponda
ao serviço frontend. Esses problemas são evidência operacional separada: ainda
não substituem nem alteram os rótulos de SLO baseados em 5xx. A validação deve
considerar categoria, entidade afetada e sobreposição temporal antes de usar
problemas como rótulos adicionais.

Para criar o dataset combinado para análise offline:

```bash
./.venv/bin/python integrations/build_slo_feature_dataset.py
```

O arquivo `data/dynatrace/astroshop_frontend_slo_training_5m.csv` combina o
SLI, as features Kubernetes, a taxa de 4xx atual e móvel (ponderada por
requisições) e os rótulos futuros. As taxas de falha 5xx móveis de 15, 30 e 60
minutos são calculadas apenas com o bucket atual e os anteriores. 4xx é uma
feature preditiva; não participa do SLI nem dos rótulos, que continuam
baseados exclusivamente em 5xx. Timestamp duplicado, intervalo irregular ou
divergência entre as séries interrompe a montagem; lacunas nos dados e rótulos
desconhecidos permanecem vazios. Este passo prepara e valida os dados, mas
ainda não treina o modelo.

Para criar uma separação temporal exploratória:

```bash
./.venv/bin/python integrations/split_slo_dataset.py
```

O arquivo `data/dynatrace/astroshop_frontend_slo_split_5m.csv` usa os primeiros
60% do tempo para treino, os próximos 20% para validação e os últimos 20% para
teste. Remove 36 buckets (3h) antes de cada fronteira, evitando que os alvos
futuros de uma partição invadam a seguinte. As sequências positivas impressas
são agrupamentos de janelas contíguas, não incidentes independentes. Com apenas
27 dias e poucos episódios temporais independentes, o resultado é exploratório;
não use esse holdout como certificação de desempenho de produção.

Para treinar os dois horizontes sem dados sintéticos e sem tocar no modelo
legado:

```bash
./.venv/bin/python mlops/src/train_dynatrace_slo.py
```

O treino compara na validação SLI, infraestrutura e combinações com e sem
features 4xx. Também compara desafios com p95/p99, OOM, reinícios e eventos
`CrashLoopBackOff`. Ausências permanecem ausências; não são convertidas em
zero. No teste, compara a combinação SLI + infraestrutura contra a mesma
combinação acrescida de 4xx e os desafios de latência/container. O modelo
candidato com 4xx é salvo em `mlops/models/dynatrace_pilot/`. O relatório
inclui um quadro de precision/recall/FPR para diferentes thresholds medido
somente na validação; isso é uma análise exploratória do trade-off, não uma
seleção de limiar para alertas. OOM kills e reinícios ficam fora do modelo
principal por serem muito esparsos; os desafiantes medem se acrescentam sinal.
A métrica de reinícios não é equivalente a `CrashLoopBackOff`, que é coletado
separadamente pelo motivo do evento Kubernetes.
Os scores do XGBoost não são calibrados nem constituem probabilidades
operacionais.

Para gerar um painel HTML de replay histórico, comparando os scores de
validação/teste com os buckets de violação 5xx, problemas Dynatrace e sinais
que mais contribuíram para o score:

```bash
./.venv/bin/python integrations/build_slo_replay_dashboard.py
```

Abra `data/dynatrace/astroshop_frontend_replay_dashboard.html` no navegador.
O painel é offline e não dispara alertas. Ele treina novamente os modelos
somente com o split `train`, usando `validation` para early stopping, e não
mostra o split de treino. As contribuições são explicações do modelo, não
causas comprovadas; logs não fazem parte dos dados coletados.

Para avaliar se os scores antecedem episódios de violação 5xx:

```bash
./.venv/bin/python integrations/evaluate_slo_early_warning.py
```

O relatório agrupa janelas de uma hora com pelo menos três buckets violados
em episódios, mede recall por episódio, lead time mediano e sequências de
avisos falsos para uma grade de scores, incluindo a fração do tempo em que o
score permaneceria acima do limiar. Sequências são agrupadas somente enquanto
buckets consecutivos permanecem acima do limiar. Problemas Dynatrace são
anexados aos episódios, incluindo problemas iniciados até 1h/3h antes, como
contexto de validação, não como target de treino. Os limiares e scores
continuam exploratórios e não ativam alertas.

Na execução atual, foram encontrados 25 episódios (10 em validação e 15 em
teste); todos coincidiram com algum intervalo de problema Dynatrace. Apenas 7
problemas começaram nas 3 horas anteriores ao episódio SLO, cerca de 3 minutos
antes da primeira violação de 5 minutos. No teste de 1h, com score de 0,5 como
exemplo exploratório, os modelos anteciparam 5/15 episódios (33%), com lead
time mediano de 20 minutos; 12 sequências de score alto ocorreram durante
episódios já em andamento. No teste de 3h, o limiar 0,2 deixou o score acima
do limiar durante 100% do período, portanto o recall aparente de 100% não
representa um alerta útil. Esses números são um diagnóstico do histórico
atual, não resultados operacionais nem comparação definitiva entre modelos.

No retreino exploratório de 05/12/2026, usando o mesmo split histórico e o SLI
total, o modelo combinado com 4xx obteve no teste de 1h average precision
0,5612 (prevalência 0,1261), ROC-AUC 0,7334, precision@0,5 0,8925 e
recall@0,5 0,4439. A avaliação por episódio permaneceu em 5/15 antecipados,
com lead mediano de 20 minutos e 12 sequências durante episódios em andamento;
não houve melhora nesse critério em relação ao resultado anterior. Para 3h,
average precision foi 0,4886 contra prevalência 0,3189, com recall@0,5 de
0,1944; os limiares baixos continuam inadequados. Este retreino não incorporou
a amostra manual sem imagens descrita abaixo, que ainda não tem positivos nem
cobertura temporal suficiente.

Na próxima coleta, incluir novos dias e condições de tráfego diferentes,
validar a cobertura e o alinhamento dos buckets e repetir a avaliação por
episódio. Tratar os novos períodos como evidência temporal futura; não escolher
um limiar de produção a partir deste replay nem considerar o score como
probabilidade calibrada.

#### SLI sem `/api/images`: amostra manual

Os dados manuais disponíveis cobrem seis janelas de quatro horas, entre
29/11/2026 e 04/12/2026: 288 buckets no total. A transformação reproduzível é:

```bash
./.venv/bin/python integrations/build_manual_no_image_sli.py
```

O script lê
`data/dynatrace/astroshop_frontend_without_images_manual_input.csv` e grava
`data/dynatrace/astroshop_frontend_sli_without_images_manual_5m.csv`. Os horários
colados estavam no fuso `America/Sao_Paulo`, apesar do sufixo `Z`; o script os
converte para UTC e registra cada bucket pelo horário de fechamento, alinhado
ao CSV de métricas existente. A conversão foi conferida contra o bucket de
30/11 22:05Z.

Nesta amostra, todos os erros 5xx foram atribuídos a imagens: o SLI sem imagens
tem zero erros e zero buckets violados. Como são janelas parciais e não há
episódios positivos no alvo próprio, esses dados não validam previsão, não
devem ser unidos ao SLI total nem usados para retreinar ou escolher limiares.
Os dois CSVs ficam em `data/dynatrace/`, diretório local ignorado pelo Git.

Para consultar os descritores e dimensões das métricas usadas, incluindo
latência e eventos Kubernetes, execute:

```bash
./.venv/bin/python integrations/discover_kubernetes_metrics.py
```

O resultado informa unidade, agregações suportadas e dimensões dos candidatos.
O coletor usa o percentil Dynatrace e converte a latência de microssegundos para
milissegundos; os eventos de CrashLoopBackOff são filtrados pelo motivo e tipo
Warning.

Para validar as dimensões das features candidatas no namespace `astroshop`,
execute:

```bash
./.venv/bin/python integrations/probe_kubernetes_features.py
```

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
