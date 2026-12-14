output "alb_dns_name" {
  description = "Public DNS name of the Application Load Balancer"
  value       = "http://${aws_lb.api.dns_name}"
}

output "ecr_repository_url" {
  description = "ECR repository URL for pushing Docker images"
  value       = aws_ecr_repository.api.repository_url
}

output "ecs_cluster_name" {
  description = "ECS cluster name"
  value       = aws_ecs_cluster.main.name
}

output "ecs_service_name" {
  description = "ECS service name"
  value       = aws_ecs_service.api.name
}

output "s3_chroma_bucket" {
  description = "S3 bucket storing ChromaDB persistence files"
  value       = aws_s3_bucket.chroma.bucket
}

output "secrets_manager_arn" {
  description = "Secrets Manager ARN storing API keys"
  value       = aws_secretsmanager_secret.api_keys.arn
}
