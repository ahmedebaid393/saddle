output "s3_bucket_name" {
  value = aws_s3_bucket.artifacts.bucket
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

output "secrets_manager_secret_name" {
  value = aws_secretsmanager_secret.master_encryption_key.name
}

output "lambda_function_name" {
  value = aws_lambda_function.audit_archiver.function_name
}
