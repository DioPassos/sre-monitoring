pipeline {
    agent any

    environment {
        IMAGE_NAME = 'ai-cloud-api'
        CONTAINER_NAME = 'ai-cloud-api'
    }

    stages {

        stage('MLOps - Train Model') {
            steps {
                sh '''
                    set -e

                    mkdir -p mlops/data mlops/models

                    echo "Checking Prometheus..."
                    curl -fsS http://127.0.0.1:9090/-/healthy

                    echo "Checking MLflow..."
                    curl -fsS http://127.0.0.1:5000/health

                    echo "Creating Python environment..."
                    python3 -m venv .venv-jenkins

                    .venv-jenkins/bin/python -m pip install --upgrade pip

                    echo "Installing MLOps dependencies..."
                    .venv-jenkins/bin/pip install -r requirements-mlops.txt

                    echo "Running MLOps pipeline..."
                    .venv-jenkins/bin/python mlops/run_pipeline.py

                    echo "Evaluating trained model..."
                    .venv-jenkins/bin/python mlops/src/evaluate_model.py

                    test -s mlops/models/cpu_model.pkl

                    echo "MLOps completed successfully!"
                '''
            }
        }

        stage('Build Docker Image') {
            steps {
                sh '''
                    docker build -t ${IMAGE_NAME}:${BUILD_NUMBER} .
                '''
            }
        }

        stage('Deploy API') {
            steps {
                sh '''
                    docker rm -f ${CONTAINER_NAME} || true

                    docker run -d \
                        --name ${CONTAINER_NAME} \
                        --restart unless-stopped \
                        --network host \
                        -e PROMETHEUS_URL=http://127.0.0.1:9090/api/v1/query \
                        ${IMAGE_NAME}:${BUILD_NUMBER}

                    sleep 5

                    curl -fsS http://localhost:8000/health
                '''
            }
        }
    }
}
