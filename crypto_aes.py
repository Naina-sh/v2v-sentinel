import os

from cryptography.fernet import Fernet


# Legacy simulator key is supplied locally and is never committed to source control.
KEY = os.getenv("V2V_FERNET_KEY")
if not KEY:
    raise RuntimeError("Set V2V_FERNET_KEY before running the legacy AES vehicle simulator.")

cipher = Fernet(KEY.encode())


def encrypt(msg: str) -> bytes:
    return cipher.encrypt(msg.encode())


def decrypt(data: bytes) -> str:
    return cipher.decrypt(data).decode()
