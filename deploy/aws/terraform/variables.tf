variable "aws_region" {
  description = "AWS region to deploy CureGraph into"
  type        = string
  default     = "us-east-1"
}

variable "project_name" {
  description = "Resource name prefix"
  type        = string
  default     = "curegraph"
}

variable "environment" {
  description = "Deployment environment name"
  type        = string
  default     = "production"
}

variable "image_tag" {
  description = "Docker image tag in ECR to deploy"
  type        = string
  default     = "latest"
}

variable "task_cpu" {
  description = "Fargate task CPU units (e.g. 512, 1024, 2048)"
  type        = number
  default     = 1024
}

variable "task_memory" {
  description = "Fargate task memory in MiB (e.g. 1024, 2048, 4096)"
  type        = number
  default     = 2048
}

variable "desired_count" {
  description = "Desired number of ECS tasks"
  type        = number
  default     = 1
}

variable "cors_origins" {
  description = "Comma-separated CORS origins"
  type        = string
  default     = "*"
}

variable "cohere_model" {
  description = "Cohere chat model ID"
  type        = string
  default     = "command-r-plus-08-2024"
}

variable "cohere_embedding_model" {
  description = "Cohere embedding model ID"
  type        = string
  default     = "embed-english-v3.0"
}

variable "cohere_api_key" {
  description = "Cohere API key (stored in AWS Secrets Manager)"
  type        = string
  sensitive   = true
}

variable "tavily_api_key" {
  description = "Tavily API key (stored in AWS Secrets Manager)"
  type        = string
  sensitive   = true
}

variable "backend_api_key" {
  description = "Optional API key required by clients calling the CureGraph API"
  type        = string
  default     = ""
  sensitive   = true
}
