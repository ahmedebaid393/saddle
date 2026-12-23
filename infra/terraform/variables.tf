variable "environment" {
  description = "Deployment environment (production defaults enforce non-destructive safeguards)"
  type        = string
  default     = "production"

  validation {
    condition     = contains(["local", "development", "staging", "production"], var.environment)
    error_message = "environment must be one of: local, development, staging, production."
  }
}

variable "aws_region" {
  description = "AWS region for Saddle resources"
  type        = string
  default     = "us-east-1"
}

variable "aws_endpoint_url" {
  description = "Endpoint URL for aws/aws-emulator (set to empty string for real AWS)"
  type        = string
  default     = "http://localhost:4566"
}

variable "aws_access_key_id" {
  description = "AWS access key ID (test for local emulator)"
  type        = string
  default     = "test"
}

variable "aws_secret_access_key" {
  description = "AWS secret access key (test for local emulator)"
  type        = string
  default     = "test"
  sensitive   = true
}

variable "bucket_name" {
  description = "S3 bucket name for raw policy docs, audit snapshots, and eval reports"
  type        = string
  default     = "saddle-artifacts"
}

variable "master_encryption_key" {
  description = "Master Fernet encryption key stored in AWS Secrets Manager"
  type        = string
  default     = "replace-with-fernet-key"
  sensitive   = true
}

variable "s3_force_destroy" {
  description = "Allow deleting non-empty S3 bucket (keep false in production to prevent data loss)"
  type        = bool
  default     = false
}

variable "secret_recovery_window_days" {
  description = "Secrets Manager recovery window in days (7-30 in prod; set 0 only for local emulator)"
  type        = number
  default     = 30

  validation {
    condition     = var.secret_recovery_window_days == 0 || (var.secret_recovery_window_days >= 7 && var.secret_recovery_window_days <= 30)
    error_message = "secret_recovery_window_days must be 0 (local only) or between 7 and 30."
  }
}
