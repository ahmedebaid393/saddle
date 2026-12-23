# -----------------------------------------------------------------------------
# S3 Bucket: Raw policy docs, immutable audit snapshots, and offline eval reports
# -----------------------------------------------------------------------------
resource "aws_s3_bucket" "artifacts" {
  bucket        = var.bucket_name
  force_destroy = var.s3_force_destroy

  lifecycle {
    precondition {
      condition     = var.environment == "local" || !var.s3_force_destroy
      error_message = "s3_force_destroy must be false outside the local environment."
    }
  }
}

resource "aws_s3_bucket_versioning" "artifacts" {
  bucket = aws_s3_bucket.artifacts.id

  versioning_configuration {
    status = "Enabled"
  }
}

# -----------------------------------------------------------------------------
# Secrets Manager: Master Fernet encryption key
# -----------------------------------------------------------------------------
resource "aws_secretsmanager_secret" "master_encryption_key" {
  name                    = "saddle/master-encryption-key"
  recovery_window_in_days = var.secret_recovery_window_days

  lifecycle {
    precondition {
      condition     = var.environment == "local" || var.secret_recovery_window_days >= 7
      error_message = "secret_recovery_window_days must be between 7 and 30 outside the local environment."
    }
  }
}

resource "aws_secretsmanager_secret_version" "master_encryption_key" {
  secret_id     = aws_secretsmanager_secret.master_encryption_key.id
  secret_string = var.master_encryption_key
}

# -----------------------------------------------------------------------------
# Event-Driven Audit Pipeline: SNS -> SQS (+ DLQ) -> Python AWS Lambda -> S3
# -----------------------------------------------------------------------------
resource "aws_sns_topic" "governance_alerts" {
  name = "saddle-governance-alerts"
}

resource "aws_sqs_queue" "audit_alerts_dlq" {
  name                      = "saddle-audit-alerts-dlq"
  message_retention_seconds = 1209600
}

resource "aws_sqs_queue" "audit_alerts" {
  name                       = "saddle-audit-alerts"
  visibility_timeout_seconds = 60
  redrive_policy = jsonencode({
    deadLetterTargetArn = aws_sqs_queue.audit_alerts_dlq.arn
    maxReceiveCount     = 3
  })
}

resource "aws_sqs_queue_policy" "allow_sns" {
  queue_url = aws_sqs_queue.audit_alerts.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid       = "AllowSNSPublish"
        Effect    = "Allow"
        Principal = { Service = "sns.amazonaws.com" }
        Action    = "sqs:SendMessage"
        Resource  = aws_sqs_queue.audit_alerts.arn
        Condition = {
          ArnEquals = { "aws:SourceArn" = aws_sns_topic.governance_alerts.arn }
        }
      }
    ]
  })
}

resource "aws_sns_topic_subscription" "alerts_to_sqs" {
  topic_arn = aws_sns_topic.governance_alerts.arn
  protocol  = "sqs"
  endpoint  = aws_sqs_queue.audit_alerts.arn
}

# -----------------------------------------------------------------------------
# IAM Role & CloudWatch Logs for Audit Archiver Lambda
# -----------------------------------------------------------------------------
resource "aws_iam_role" "audit_archiver_lambda" {
  name = "saddle-audit-archiver-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Action    = "sts:AssumeRole"
        Effect    = "Allow"
        Principal = { Service = "lambda.amazonaws.com" }
      }
    ]
  })
}

resource "aws_iam_role_policy" "audit_archiver_lambda" {
  name = "saddle-audit-archiver-policy"
  role = aws_iam_role.audit_archiver_lambda.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "sqs:ReceiveMessage",
          "sqs:DeleteMessage",
          "sqs:GetQueueAttributes",
        ]
        Resource = aws_sqs_queue.audit_alerts.arn
      },
      {
        Effect   = "Allow"
        Action   = ["s3:PutObject"]
        Resource = "${aws_s3_bucket.artifacts.arn}/audit-alerts/*"
      },
      {
        Effect = "Allow"
        Action = [
          "logs:CreateLogGroup",
          "logs:CreateLogStream",
          "logs:PutLogEvents",
        ]
        Resource = "*"
      }
    ]
  })
}

resource "aws_cloudwatch_log_group" "audit_archiver" {
  name              = "/aws/lambda/saddle-audit-archiver"
  retention_in_days = 14
}

# -----------------------------------------------------------------------------
# Python AWS Lambda: Archive governance alerts from SQS into S3
# -----------------------------------------------------------------------------
data "archive_file" "audit_archiver_zip" {
  type        = "zip"
  source_file = "${path.module}/../../lambdas/audit_archiver/handler.py"
  output_path = "${path.module}/build/audit_archiver.zip"
}

resource "aws_lambda_function" "audit_archiver" {
  function_name    = "saddle-audit-archiver"
  role             = aws_iam_role.audit_archiver_lambda.arn
  runtime          = "python3.12"
  handler          = "handler.handler"
  filename         = data.archive_file.audit_archiver_zip.output_path
  source_code_hash = data.archive_file.audit_archiver_zip.output_base64sha256
  timeout          = 30

  environment {
    variables = {
      AUDIT_S3_BUCKET  = aws_s3_bucket.artifacts.bucket
      AWS_ENDPOINT_URL = var.aws_endpoint_url
    }
  }

  depends_on = [aws_cloudwatch_log_group.audit_archiver]
}

resource "aws_lambda_event_source_mapping" "sqs_trigger" {
  event_source_arn        = aws_sqs_queue.audit_alerts.arn
  function_name           = aws_lambda_function.audit_archiver.arn
  batch_size              = 5
  function_response_types = ["ReportBatchItemFailures"]
}
