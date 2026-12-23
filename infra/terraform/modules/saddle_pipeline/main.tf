variable "aws_endpoint_url" {
  type = string
}

variable "bucket_id" {
  type = string
}

variable "bucket_arn" {
  type = string
}

variable "bucket_name" {
  type = string
}

variable "secret_id" {
  type = string
}

variable "master_encryption_key" {
  type      = string
  sensitive = true
}

variable "lambda_source_file" {
  type = string
}

variable "lambda_zip_output_path" {
  type = string
}

resource "aws_s3_bucket_versioning" "artifacts" {
  bucket = var.bucket_id

  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_secretsmanager_secret_version" "master_encryption_key" {
  secret_id     = var.secret_id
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
        Resource = "${var.bucket_arn}/audit-alerts/*"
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
  source_file = var.lambda_source_file
  output_path = var.lambda_zip_output_path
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
      AUDIT_S3_BUCKET  = var.bucket_name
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

output "sns_topic_arn" {
  value = aws_sns_topic.governance_alerts.arn
}

output "sqs_queue_url" {
  value = aws_sqs_queue.audit_alerts.url
}

output "sqs_dlq_url" {
  value = aws_sqs_queue.audit_alerts_dlq.url
}

output "lambda_function_name" {
  value = aws_lambda_function.audit_archiver.function_name
}
