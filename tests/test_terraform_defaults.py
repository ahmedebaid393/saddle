import re
from pathlib import Path

TERRAFORM_DIR = Path(__file__).resolve().parent.parent / "infra" / "terraform"


def test_terraform_safe_deletion_defaults_and_production_preconditions() -> None:
    variables_hcl = (TERRAFORM_DIR / "variables.tf").read_text(encoding="utf-8")
    main_hcl = (TERRAFORM_DIR / "main.tf").read_text(encoding="utf-8")
    local_example = (TERRAFORM_DIR / "local.tfvars.example").read_text(encoding="utf-8")
    prod_override = (TERRAFORM_DIR / "prod_lifecycle_override.tf.example").read_text(
        encoding="utf-8"
    )
    tf_test = (TERRAFORM_DIR / "tests" / "production_safeguards.tftest.hcl").read_text(
        encoding="utf-8"
    )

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

    # Enforced production preconditions in main.tf (not just defaults)
    assert "force_destroy = var.s3_force_destroy" in main_hcl
    assert 'var.environment == "local" || !var.s3_force_destroy' in main_hcl
    assert "recovery_window_in_days = var.secret_recovery_window_days" in main_hcl
    assert 'var.environment == "local" || var.secret_recovery_window_days >= 7' in main_hcl

    # Local example explicitly opts into environment = "local"
    assert 'environment                 = "local"' in local_example
    assert "s3_force_destroy" in local_example
    assert "secret_recovery_window_days" in local_example

    # Production prevent_destroy override template covers both critical resources
    assert len(re.findall(r"^\s+prevent_destroy\s*=\s*true\s*$", prod_override, re.MULTILINE)) == 2

    # Native Terraform validation test suite covers unsafe production overrides
    assert "rejects_force_destroy_in_production" in tf_test
    assert "rejects_zero_recovery_window_in_production" in tf_test
