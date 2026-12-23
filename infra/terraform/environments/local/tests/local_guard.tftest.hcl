mock_provider "aws" {}

run "allows_local_emulator_endpoint" {
  command = plan

  assert {
    condition     = aws_s3_bucket.artifacts.force_destroy == true
    error_message = "Local emulator root should allow ephemeral S3 teardown."
  }

  assert {
    condition     = aws_secretsmanager_secret.master_encryption_key.recovery_window_in_days == 0
    error_message = "Local emulator root should allow immediate secret teardown."
  }
}

run "rejects_real_aws_endpoint_in_local_root" {
  command = plan

  variables {
    aws_endpoint_url = ""
  }

  expect_failures = [
    var.aws_endpoint_url,
  ]
}
