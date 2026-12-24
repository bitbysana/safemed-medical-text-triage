from django.shortcuts import render

from shared.enums import Method

from ..services import (
    chart_data,
    method_rows,
    model_ready,
    read_result,
    handoff_data,
    read_summary,
    deferral_rows,
    pipeline_steps,
)


def overview(request):
    metrics = read_result("metrics.json")
    context = {
        "metrics": metrics,
        "steps": pipeline_steps(),
        "training": read_result("training_log.json"),
    }

    if metrics:
        context["handoff"] = handoff_data(metrics)
        context["raw"] = metrics["methods"][Method.SOFTMAX]
        context["scaled"] = metrics["methods"][Method.TEMPERATURE]

    return render(request, "dashboard/overview.html", context)


def triage(request):
    context = {"ready": model_ready(), "rule": read_result("abstention_rule.json")}

    return render(request, "dashboard/triage.html", context)


def results(request):
    metrics = read_result("metrics.json")
    context = {"metrics": metrics, "training": read_result("training_log.json")}

    if metrics:
        context["charts"] = chart_data(metrics)
        context["methods"] = method_rows(metrics)
        context["deferral"] = deferral_rows(metrics)

    return render(request, "dashboard/results.html", context)


def failures(request):
    context = {
        "summary": read_result("failure_summary.json"),
        "examples": read_result("failure_examples.json"),
    }

    return render(request, "dashboard/failures.html", context)


def about(request):
    context = {"summary": read_summary(), "training": read_result("training_log.json")}

    return render(request, "dashboard/about.html", context)
