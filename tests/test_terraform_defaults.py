import re
from pathlib import Path

TERRAFORM_DIR = Path(__file__).resolve().parent.parent / "infra" / "terraform"


def test_terraform_safe_deletion_defaults_and_production_prevent_destroy() -> None:
    variables_hcl = (TERRAFORM_DIR / "variables.tf").read_text(encoding="utf-8")
    main_hcl = (TERRAFORM_DIR / "main.tf").read_text(encoding="utf-8")
    local_hcl = (TERRAFORM_DIR / "environments" / "local" / "main.tf").read_text(encoding="utf-8")
    tf_test = (TERRAFORM_DIR / "tests" / "production_safeguards.tftest.hcl").read_text(
        encoding="utf-8"
    )

    # Invalid duplicate-resource overlay file must not exist
    assert not (TERRAFORM_DIR / "prod_lifecycle_override.tf.example").exists()

    env_block = re.search(
        r'variable "environment"\s*\{([^}]*(?:\{[^}]*\}[^}]*)*)\}',
        variables_hcl,
    )
    assert env_block is not None
    assert re.search(r'default\s*=\s*"production"', env_block.group(1)) is not None

    s3_block = re.search(r'variable "s3_force_destroy"\s*\{([^}]*)\}', variables_hcl)
    assert s3_block is not None
    assert re.search(r"default\s*=\s*false\b", s3_block.group(1)) is not None

    secret_block = re.search(
        r'variable "secret_recovery_window_days"\s*\{([^}]*(?:\{[^}]*\}[^}]*)*)\}',
        variables_hcl,
    )
    assert secret_block is not None
    assert re.search(r"default\s*=\s*30\b", secret_block.group(1)) is not None

    # Canonical production root embeds literal prevent_destroy = true + preconditions directly
    assert main_hcl.count('resource "aws_s3_bucket" "artifacts"') == 1
    assert main_hcl.count('resource "aws_secretsmanager_secret" "master_encryption_key"') == 1
    assert len(re.findall(r"^\s+prevent_destroy\s*=\s*true\s*$", main_hcl, re.MULTILINE)) == 2
    assert 'var.environment == "local" || !var.s3_force_destroy' in main_hcl
    assert 'var.environment == "local" || var.secret_recovery_window_days >= 7' in main_hcl

    # Local emulator root restricts endpoint to localhost/127.0.0.1/aws-emulator
    assert "localhost|127\\\\.0\\\\.0\\\\.1|aws-emulator" in local_hcl

    # Native Terraform validation test suite covers unsafe production overrides
    assert "rejects_force_destroy_in_production" in tf_test
    assert "rejects_zero_recovery_window_in_production" in tf_test


def test_terraform_moved_blocks_cover_every_pipeline_module_resource() -> None:
    module_hcl = (TERRAFORM_DIR / "modules" / "saddle_pipeline" / "main.tf").read_text(
        encoding="utf-8"
    )
    moved_hcl = (TERRAFORM_DIR / "moved.tf").read_text(encoding="utf-8")

    module_resources = re.findall(r'^resource\s+"([^"]+)"\s+"([^"]+)"\s*\{', module_hcl, re.M)
    assert len(module_resources) == 12

    moved_pairs = set(
        re.findall(
            r"moved\s*\{\s*from\s*=\s*([^\s]+)\s+to\s*=\s*([^\s]+)\s*\}",
            moved_hcl,
            re.S,
        )
    )
    for res_type, res_name in module_resources:
        src = f"{res_type}.{res_name}"
        dst = f"module.pipeline.{res_type}.{res_name}"
        assert (src, dst) in moved_pairs, f"Missing moved block: {src} -> {dst}"
