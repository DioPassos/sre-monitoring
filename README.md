# AI Cloud Monitoring & MLOps

An end-to-end MLOps pipeline on AWS EC2 that forecasts CPU usage 5 minutes ahead
and deploys the model automatically.

## Features
- CPU forecasting model (scikit-learn), promoted to production only if it beats the persistence baseline
- CI/CD with Jenkins: tests, build, deploy, smoke test
- Automatic rollback if the new version does not respond
- Model versioning and registry with MLflow
- Live monitoring with Prometheus, Node Exporter and Grafana

## Stack
AWS EC2, Docker, Jenkins, MLflow, Prometheus, Grafana, Python, scikit-learn

## Credits
Based on the workshop guide by Brahim Abir.
