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
