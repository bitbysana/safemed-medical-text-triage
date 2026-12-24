from decouple import Csv, config

from .base import *

DEBUG = config("DEBUG", default=False, cast=bool)

ALLOWED_HOSTS = config("ALLOWED_HOSTS", cast=Csv())
CSRF_TRUSTED_ORIGINS = config("CSRF_TRUSTED_ORIGINS", default="", cast=Csv())

CSRF_COOKIE_SECURE = True
SECURE_CONTENT_TYPE_NOSNIFF = True
