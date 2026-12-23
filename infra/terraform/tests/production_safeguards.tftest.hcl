mock_provider "aws" {}

run "allows_safe_production_defaults" {
  command = plan

  variables {
    environment = "production"
  }

  assert {
    condition     = aws_s3_bucket.artifacts.force_destroy == false
    error_message = "Production S3 bucket must default to force_destroy = false."
  }

  assert {
    condition     = aws_secretsmanager_secret.master_encryption_key.recovery_window_in_days == 30
    error_message = "Production Secrets Manager secret must default to a 30-day recovery window."
  }
}

run "rejects_force_destroy_in_production" {
  command = plan

  variables {
    environment      = "production"
    s3_force_destroy = true
  }

  expect_failures = [
    aws_s3_bucket.artifacts,
  ]
}

run "rejects_force_destroy_in_staging" {
  command = plan

  variables {
    environment      = "staging"
    s3_force_destroy = true
  }

  expect_failures = [
    aws_s3_bucket.artifacts,
  ]
}

run "rejects_zero_recovery_window_in_production" {
  command = plan

  variables {
    environment                 = "production"
    secret_recovery_window_days = 0
  }

  expect_failures = [
    aws_secretsmanager_secret.master_encryption_key,
  ]
}

run "allows_ephemeral_overrides_in_local" {
  command = plan

  variables {
    environment                 = "local"
    s3_force_destroy            = true
    secret_recovery_window_days = 0
  }

  assert {
    condition     = aws_s3_bucket.artifacts.force_destroy == true
    error_message = "Local environment should allow s3_force_destroy = true."
  }

  assert {
    condition     = aws_secretsmanager_secret.master_encryption_key.recovery_window_in_days == 0
    error_message = "Local environment should allow secret_recovery_window_days = 0."
  }
}
