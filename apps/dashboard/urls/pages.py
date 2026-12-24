from django.urls import path

from ..views import about, failures, overview, results, triage

urlpatterns = [
    path("", overview, name="overview"),
    path("triage/", triage, name="triage"),
    path("results/", results, name="results"),
    path("failures/", failures, name="failures"),
    path("about/", about, name="about"),
]
