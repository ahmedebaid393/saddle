from cryptography.fernet import Fernet


def encrypt_secret(plaintext: str, key: str) -> str:
    return Fernet(key.encode()).encrypt(plaintext.encode()).decode()


def decrypt_secret(ciphertext: str, key: str) -> str:
    return Fernet(key.encode()).decrypt(ciphertext.encode()).decode()


def mask_secret(secret: str | None) -> str | None:
    if secret is None:
        return None

    if len(secret) <= 8:
        return "*****"

    return f"{secret[:4]}...{secret[-4:]}"
