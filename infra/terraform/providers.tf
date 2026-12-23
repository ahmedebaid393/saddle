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

provider "aws" {
  region                      = var.aws_region
  access_key                  = var.aws_access_key_id
  secret_key                  = var.aws_secret_access_key
  s3_use_path_style           = var.aws_endpoint_url != ""
  skip_credentials_validation = var.aws_endpoint_url != ""
  skip_metadata_api_check     = var.aws_endpoint_url != ""
  skip_requesting_account_id  = var.aws_endpoint_url != ""

  dynamic "endpoints" {
    for_each = var.aws_endpoint_url != "" ? [1] : []
    content {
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
}
