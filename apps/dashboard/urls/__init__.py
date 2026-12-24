from .api import urlpatterns as api_urls
from .pages import urlpatterns as pages_urls

urlpatterns = pages_urls + api_urls

__all__ = ("urlpatterns",)
