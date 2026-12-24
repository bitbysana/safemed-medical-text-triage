NAVIGATION = (
    {"name": "overview", "label": "Overview"},
    {"name": "triage", "label": "Triage"},
    {"name": "results", "label": "Results"},
    {"name": "failures", "label": "Failures"},
    {"name": "about", "label": "Data and limits"},
)


def navigation(request):
    match = request.resolver_match

    return {"navigation": NAVIGATION, "active_page": match.url_name if match else ""}
