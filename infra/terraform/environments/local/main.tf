terraform {
  required_version = ">= 1.6.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.80"
    }
    archive = {
      source  = "hashicorp/archive"
      version = "~> 2.7"
    }
  }
}

variable "aws_region" {
  type    = string
  default = "us-east-1"
}

variable "aws_endpoint_url" {
  description = "Local aws/aws-emulator endpoint URL (must remain loopback/local)"
  type        = string
  default     = "http://localhost:4566"

  validation {
    condition     = can(regex("^https?://(localhost|127\\.0\\.0\\.1|aws-emulator)(:[0-9]+)?$", var.aws_endpoint_url))
    error_message = "Local Terraform root only targets localhost/127.0.0.1/aws-emulator endpoints."
  }
}

variable "bucket_name" {
  type    = string
  default = "saddle-artifacts"
}

variable "master_encryption_key" {
  type      = string
  default   = "replace-with-fernet-key"
  sensitive = true
}

provider "aws" {
  region                      = var.aws_region
  access_key                  = "test"
  secret_key                  = "test"
  s3_use_path_style           = true
  skip_credentials_validation = true
  skip_metadata_api_check     = true
  skip_requesting_account_id  = true

  endpoints {
    s3             = var.aws_endpoint_url
    secretsmanager = var.aws_endpoint_url
    sns            = var.aws_endpoint_url
    sqs            = var.aws_endpoint_url
    iam            = var.aws_endpoint_url
    lambda         = var.aws_endpoint_url
    cloudwatchlogs = var.aws_endpoint_url
    sts            = var.aws_endpoint_url
  }
}

# Ephemeral local-only resources (safe for `terraform destroy` against aws-emulator)
resource "aws_s3_bucket" "artifacts" {
  bucket        = var.bucket_name
  force_destroy = true
}

resource "aws_secretsmanager_secret" "master_encryption_key" {
  name                    = "saddle/master-encryption-key"
  recovery_window_in_days = 0
}

module "pipeline" {
  source = "../../modules/saddle_pipeline"

  aws_endpoint_url       = var.aws_endpoint_url
  bucket_id              = aws_s3_bucket.artifacts.id
  bucket_arn             = aws_s3_bucket.artifacts.arn
  bucket_name            = aws_s3_bucket.artifacts.bucket
  secret_id              = aws_secretsmanager_secret.master_encryption_key.id
  master_encryption_key  = var.master_encryption_key
  lambda_source_file     = "${path.module}/../../../../lambdas/audit_archiver/handler.py"
  lambda_zip_output_path = "${path.module}/build/audit_archiver.zip"
}

output "s3_bucket_name" {
  value = aws_s3_bucket.artifacts.bucket
}

output "sns_topic_arn" {
  value = module.pipeline.sns_topic_arn
}

output "sqs_queue_url" {
  value = module.pipeline.sqs_queue_url
}

output "sqs_dlq_url" {
  value = module.pipeline.sqs_dlq_url
}

output "secrets_manager_secret_name" {
  value = aws_secretsmanager_secret.master_encryption_key.name
}

output "lambda_function_name" {
  value = module.pipeline.lambda_function_name
}
