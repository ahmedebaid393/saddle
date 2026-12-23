# -----------------------------------------------------------------------------
# Production-Hardened Root: Stateful S3 Bucket & Secrets Manager Secret
# Both critical resources enforce literal `lifecycle { prevent_destroy = true }`
# directly in their canonical declarations (no duplicate overlay files) plus
# preconditions rejecting destructive overrides outside `local`.
# For disposable local aws/aws-emulator runs, use `infra/terraform/environments/local/`.
# -----------------------------------------------------------------------------
resource "aws_s3_bucket" "artifacts" {
  bucket        = var.bucket_name
  force_destroy = var.s3_force_destroy

  lifecycle {
    prevent_destroy = true

    precondition {
      condition     = var.environment == "local" || !var.s3_force_destroy
      error_message = "s3_force_destroy must be false outside the local environment."
    }
  }
}

resource "aws_secretsmanager_secret" "master_encryption_key" {
  name                    = "saddle/master-encryption-key"
  recovery_window_in_days = var.secret_recovery_window_days

  lifecycle {
    prevent_destroy = true

    precondition {
      condition     = var.environment == "local" || var.secret_recovery_window_days >= 7
      error_message = "secret_recovery_window_days must be between 7 and 30 outside the local environment."
    }
  }
}

module "pipeline" {
  source = "./modules/saddle_pipeline"

  aws_endpoint_url       = var.aws_endpoint_url
  bucket_id              = aws_s3_bucket.artifacts.id
  bucket_arn             = aws_s3_bucket.artifacts.arn
  bucket_name            = aws_s3_bucket.artifacts.bucket
  secret_id              = aws_secretsmanager_secret.master_encryption_key.id
  master_encryption_key  = var.master_encryption_key
  lambda_source_file     = "${path.module}/../../lambdas/audit_archiver/handler.py"
  lambda_zip_output_path = "${path.module}/build/audit_archiver.zip"
}
