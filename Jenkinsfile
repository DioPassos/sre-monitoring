pipeline {
    agent any

    options {
        disableConcurrentBuilds()
        buildDiscarder(logRotator(numToKeepStr: '15'))
    }

    environment {
        IMAGE_NAME          = 'ai-cloud-api'
        CONTAINER_NAME      = 'ai-cloud-api'
        PROMETHEUS_URL      = 'http://127.0.0.1:9090/api/v1/query'
        MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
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
    }
}
