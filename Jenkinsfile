pipeline {
    agent any

    environment {
        IMAGE_NAME = 'ai-cloud-api'
        CONTAINER_NAME = 'ai-cloud-api'
    }

    stages {
        stage('Build Docker Image') {
            steps {
                sh 'docker build -t ${IMAGE_NAME}:${BUILD_NUMBER} .'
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
