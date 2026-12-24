import json
from django.http import JsonResponse
from django.views.decorators.http import require_POST

import constants
from src.text_utils import word_count

from ..services import ModelNotReady, predict


def error(message, status=400):
    return JsonResponse({"error": message}, status=status)


@require_POST
def predict_statement(request):
    try:
        payload = json.loads(request.body)
    except ValueError:
        return error("Send the statement as JSON.")

    text = payload.get("text") if isinstance(payload, dict) else None

    if not isinstance(text, str) or word_count(text) < constants.MIN_WORDS:
        return error(f"Write at least {constants.MIN_WORDS} words.")
    if len(text) > constants.MAX_INPUT_CHARS:
        return error(f"Keep it under {constants.MAX_INPUT_CHARS:,} characters.")

    try:
        return JsonResponse(predict(text))
    except ModelNotReady:
        return error("The model is not trained yet. Run python -m pipeline.train first.", 503)
