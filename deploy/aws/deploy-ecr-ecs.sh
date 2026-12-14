#!/usr/bin/env bash
set -euo pipefail

AWS_REGION="${AWS_REGION:-us-east-1}"
ECR_REPO="${ECR_REPO:-curegraph-api}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
ECS_CLUSTER="${ECS_CLUSTER:-curegraph-production-cluster}"
ECS_SERVICE="${ECS_SERVICE:-curegraph-production-service}"

ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
REGISTRY="${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
IMAGE_URI="${REGISTRY}/${ECR_REPO}:${IMAGE_TAG}"

echo "Logging into ECR: ${REGISTRY}"
aws ecr get-login-password --region "${AWS_REGION}" | docker login --username AWS --password-stdin "${REGISTRY}"

echo "Building Docker image: ${IMAGE_URI}"
docker build --platform linux/amd64 -t "${IMAGE_URI}" .

echo "Pushing image to ECR: ${IMAGE_URI}"
docker push "${IMAGE_URI}"

echo "Triggering ECS deployment on ${ECS_CLUSTER}/${ECS_SERVICE}"
aws ecs update-service \
  --region "${AWS_REGION}" \
  --cluster "${ECS_CLUSTER}" \
  --service "${ECS_SERVICE}" \
  --force-new-deployment >/dev/null

echo "Deployment triggered successfully: ${IMAGE_URI}"
