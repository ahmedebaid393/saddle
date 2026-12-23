# -----------------------------------------------------------------------------
# State Migration Blocks: Root Module -> `module.pipeline`
#
# Commit 59e9f72 refactored stateless audit-pipeline resources from the root
# Terraform module into `module.pipeline` (`./modules/saddle_pipeline`).
# These `moved` blocks preserve all 12 existing managed resources in-place
# without destroy/recreate on existing deployments.
#
# Keep this file until every existing deployment has successfully applied the
# state migration (see `docs/operations.md` -> "Terraform State Migration").
# -----------------------------------------------------------------------------

moved {
  from = aws_s3_bucket_versioning.artifacts
  to   = module.pipeline.aws_s3_bucket_versioning.artifacts
}

moved {
  from = aws_secretsmanager_secret_version.master_encryption_key
  to   = module.pipeline.aws_secretsmanager_secret_version.master_encryption_key
}

moved {
  from = aws_sns_topic.governance_alerts
  to   = module.pipeline.aws_sns_topic.governance_alerts
}

moved {
  from = aws_sqs_queue.audit_alerts_dlq
  to   = module.pipeline.aws_sqs_queue.audit_alerts_dlq
}

moved {
  from = aws_sqs_queue.audit_alerts
  to   = module.pipeline.aws_sqs_queue.audit_alerts
}

moved {
  from = aws_sqs_queue_policy.allow_sns
  to   = module.pipeline.aws_sqs_queue_policy.allow_sns
}

moved {
  from = aws_sns_topic_subscription.alerts_to_sqs
  to   = module.pipeline.aws_sns_topic_subscription.alerts_to_sqs
}

moved {
  from = aws_iam_role.audit_archiver_lambda
  to   = module.pipeline.aws_iam_role.audit_archiver_lambda
}

moved {
  from = aws_iam_role_policy.audit_archiver_lambda
  to   = module.pipeline.aws_iam_role_policy.audit_archiver_lambda
}

moved {
  from = aws_cloudwatch_log_group.audit_archiver
  to   = module.pipeline.aws_cloudwatch_log_group.audit_archiver
}

moved {
  from = aws_lambda_function.audit_archiver
  to   = module.pipeline.aws_lambda_function.audit_archiver
}

moved {
  from = aws_lambda_event_source_mapping.sqs_trigger
  to   = module.pipeline.aws_lambda_event_source_mapping.sqs_trigger
}
