from django.urls import path

from ..views import predict_statement

urlpatterns = [
    path("api/predict/", predict_statement, name="predict_statement"),
]
