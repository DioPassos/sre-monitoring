pipeline {
    agent any

    options {
        disableConcurrentBuilds()
        buildDiscarder(logRotator(numToKeepStr: '15'))
    }

    parameters {
        booleanParam(name: 'RETRAIN', defaultValue: false,
                     description: 'Cocher pour reentrainer le modele sur le jeu de reference (il ne passe en production que s il bat la persistance)')
    }

    environment {
        IMAGE_NAME          = 'ai-cloud-api'
        CONTAINER_NAME      = 'ai-cloud-api'
        PROMETHEUS_URL      = 'http://127.0.0.1:9090/api/v1/query'
        MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
        TEST_CYCLE          = '3'
    }

    stages {

        stage('Prepare Python') {
            steps {
                sh '''
                    set -e
                    python3 -m venv .venv-jenkins
                    .venv-jenkins/bin/pip install -q -r requirements-mlops.txt
                    .venv-jenkins/bin/python -c "import sklearn, mlflow; print('sklearn', sklearn.__version__, '| mlflow', mlflow.__version__)"
                '''
            }
        }

        stage('Tests') {
            steps {
                sh '''
                    set -e
                    .venv-jenkins/bin/python -m py_compile api/main.py mlops/src/*.py
                    .venv-jenkins/bin/python -c "
import sys; sys.path.insert(0, 'mlops/src')
import features as f
assert f.FEATURES == ['cpu_usage_percent', 'cpu_change_1m', 'cpu_change_5m']
d = f.live_features(50, 40, 10)
assert d['cpu_change_1m'] == 10 and d['cpu_change_5m'] == 40
print('Tests OK')
"
                '''
            }
        }

        stage('Monitoring Check') {
            steps {
                sh '''
                    set -e
                    echo -n "Prometheus : "
                    curl -fsS http://127.0.0.1:9090/-/healthy
                    echo
                    echo -n "Node Exporter (compteurs CPU) : "
                    curl -fsS http://127.0.0.1:9100/metrics | grep -c '^node_cpu_seconds_total'
                    echo -n "Grafana : "
                    curl -fsS http://127.0.0.1:3000/api/health
                    echo
                    .venv-jenkins/bin/python -c "
import json, urllib.request, urllib.parse
def q(query):
    url = 'http://127.0.0.1:9090/api/v1/query?' + urllib.parse.urlencode({'query': query})
    return json.load(urllib.request.urlopen(url, timeout=10))['data']['result']
up = q('up{job=\\"node\\"}')[0]['value'][1]
print('Cible node collectee par Prometheus :', 'UP' if up == '1' else 'DOWN')
assert up == '1'
cpu = float(q('100 * (1 - avg(rate(node_cpu_seconds_total{mode=\\"idle\\"}[5m])))')[0]['value'][1])
print(f'CPU actuel (moyenne 5 min) : {cpu:.2f} %')
"
                '''
            }
        }

        stage('Train Model') {
            when { expression { return params.RETRAIN } }
            steps {
                sh '''
                    set -e
                    curl -fsS http://127.0.0.1:5000/health
                    echo
                    .venv-jenkins/bin/python mlops/src/train_reference.py --test-cycle ${TEST_CYCLE} --register
                '''
            }
        }

        stage('MLflow Registry') {
            steps {
                sh '''
                    set -e
                    curl -fsS http://127.0.0.1:5000/health
                    echo
                    .venv-jenkins/bin/python mlops/src/fetch_production_model.py
                    .venv-jenkins/bin/python -c "
import json
from mlflow import MlflowClient
info = json.load(open('mlops/models/model_info.json'))
m = MlflowClient().get_run(info['run_id']).data.metrics
print('Modele en production : version', info['version'], '| run', info['run_id'])
print('MAE modele = %.2f | MAE persistance = %.2f | R2 = %.3f' % (m['MAE'], m['persistence_MAE'], m['R2']))
"
                '''
            }
        }
        stage('Build Docker Image') {
            steps {
                sh '''
                    set -e
                    docker build -t ${IMAGE_NAME}:${BUILD_NUMBER} .
                    echo "===== MODELE CONTENU DANS L'IMAGE ${IMAGE_NAME}:${BUILD_NUMBER} ====="
                    docker run --rm ${IMAGE_NAME}:${BUILD_NUMBER} cat /app/mlops/models/model_info.json
                    echo
                    docker images ${IMAGE_NAME}:${BUILD_NUMBER} --format 'Taille de l image : {{.Size}}'
                '''
            }
        }
        stage('Deploy API (with rollback)') {
            steps {
                sh '''
                    set -e
                    PREVIOUS_IMAGE=$(docker inspect -f '{{.Config.Image}}' ${CONTAINER_NAME} 2>/dev/null || echo none)
                    echo "Image actuellement en service : $PREVIOUS_IMAGE"

                    docker rm -f ${CONTAINER_NAME} || true
                    docker run -d --name ${CONTAINER_NAME} --restart unless-stopped --network host \
                        -e PROMETHEUS_URL=${PROMETHEUS_URL} ${IMAGE_NAME}:${BUILD_NUMBER}

                    OK=0
                    for i in $(seq 1 12); do
                        if curl -fsS http://localhost:8000/health && curl -fsS http://localhost:8000/metrics | grep -q '^ai_model_info'; then
                            OK=1
                            break
                        fi
                        sleep 5
                    done

                    if [ "$OK" != "1" ]; then
                        echo "ECHEC : la nouvelle version ne repond pas. Retour a : $PREVIOUS_IMAGE"
                        docker logs --tail 50 ${CONTAINER_NAME} || true
                        docker rm -f ${CONTAINER_NAME} || true
                        if [ "$PREVIOUS_IMAGE" != "none" ]; then
                            docker run -d --name ${CONTAINER_NAME} --restart unless-stopped --network host \
                                -e PROMETHEUS_URL=${PROMETHEUS_URL} $PREVIOUS_IMAGE
                        fi
                        exit 1
                    fi
                    echo
                    echo "Deploiement reussi : ${IMAGE_NAME}:${BUILD_NUMBER} (precedente : $PREVIOUS_IMAGE)"
                '''
            }
        }
        stage('Smoke Test') {
            steps {
                sh 'curl -fsS http://localhost:8000/predict-live; echo'
            }
        }

        stage('Monitoring Verification') {
            steps {
                sh '''
                    set -e
                    .venv-jenkins/bin/python -c "
import json, time, urllib.request, urllib.parse
info = json.load(open('mlops/models/model_info.json'))
def q(query):
    url = 'http://127.0.0.1:9090/api/v1/query?' + urllib.parse.urlencode({'query': query})
    return json.load(urllib.request.urlopen(url, timeout=10))['data']['result']
for i in range(12):
    up = q('up{job=\\"ai-cloud-api\\"}')
    versions = [s['metric'].get('version') for s in q('ai_model_info')]
    if up and up[0]['value'][1] == '1' and info['version'] in versions:
        print('Prometheus collecte l API : UP | version du modele vue par Prometheus :', info['version'])
        break
    time.sleep(5)
else:
    raise SystemExit('ECHEC : Prometheus ne voit pas la nouvelle version du modele')
cpu = float(q('ai_current_cpu_usage_percent')[0]['value'][1])
pred = float(q('ai_predicted_cpu_usage_percent')[0]['value'][1])
print(f'Vu par Prometheus : CPU actuel = {cpu:.2f} % | prediction a 5 min = {pred:.2f} %')
"
                '''
            }
        }
    }

    post {
        always {
            sh '''
                docker images ${IMAGE_NAME} --format '{{.Tag}}' | grep -E '^[0-9]+$' | sort -n | head -n -5 \
                    | xargs -r -I{} docker rmi ${IMAGE_NAME}:{} || true
            '''
        }
    }
}
