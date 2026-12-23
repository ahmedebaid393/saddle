import re
from pathlib import Path

TERRAFORM_DIR = Path(__file__).resolve().parent.parent / "infra" / "terraform"


def test_terraform_safe_deletion_defaults() -> None:
    variables_hcl = (TERRAFORM_DIR / "variables.tf").read_text(encoding="utf-8")
    main_hcl = (TERRAFORM_DIR / "main.tf").read_text(encoding="utf-8")
    local_example = (TERRAFORM_DIR / "local.tfvars.example").read_text(encoding="utf-8")

    s3_block = re.search(r'variable "s3_force_destroy"\s*\{([^}]*)\}', variables_hcl)
    assert s3_block is not None
    assert re.search(r"default\s*=\s*false\b", s3_block.group(1)) is not None

    secret_block = re.search(
        r'variable "secret_recovery_window_days"\s*\{([^}]*(?:\{[^}]*\}[^}]*)*)\}',
        variables_hcl,
    )
    assert secret_block is not None
    assert re.search(r"default\s*=\s*30\b", secret_block.group(1)) is not None

    assert "force_destroy = var.s3_force_destroy" in main_hcl
    assert "recovery_window_in_days = var.secret_recovery_window_days" in main_hcl
    assert "s3_force_destroy" in local_example
    assert "secret_recovery_window_days" in local_example
