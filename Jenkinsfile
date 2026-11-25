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
    }
}
