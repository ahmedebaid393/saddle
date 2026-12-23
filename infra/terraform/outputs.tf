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
