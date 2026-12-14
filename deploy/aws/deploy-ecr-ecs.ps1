param(
    [string]$AwsRegion = "us-east-1",
    [string]$EcrRepo = "curegraph-api",
    [string]$ImageTag = "latest",
    [string]$EcsCluster = "curegraph-production-cluster",
    [string]$EcsService = "curegraph-production-service"
)

$ErrorActionPreference = "Stop"

$AccountId = (aws sts get-caller-identity --query Account --output text).Trim()
if (-not $AccountId) {
    throw "Failed to resolve AWS Account ID. Ensure AWS CLI is configured."
}

$Registry = "$AccountId.dkr.ecr.$AwsRegion.amazonaws.com"
$ImageUri = "$Registry/${EcrRepo}:$ImageTag"

Write-Host "Logging into ECR: $Registry"
aws ecr get-login-password --region $AwsRegion | docker login --username AWS --password-stdin $Registry

Write-Host "Building Docker image: $ImageUri"
docker build --platform linux/amd64 -t $ImageUri .

Write-Host "Pushing image to ECR: $ImageUri"
docker push $ImageUri

Write-Host "Forcing new ECS deployment for $EcsService on $EcsCluster..."
aws ecs update-service `
    --region $AwsRegion `
    --cluster $EcsCluster `
    --service $EcsService `
    --force-new-deployment | Out-Null

Write-Host "Deployment triggered successfully for $ImageUri"
