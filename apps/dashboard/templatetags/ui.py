from django import template

register = template.Library()


@register.filter
def percent(value, digits=1):
    return "–" if value is None else f"{value * 100:.{digits}f}%"


@register.filter
def points(value, digits=1):
    return "–" if value is None else f"{value * 100:+.{digits}f} pts"


@register.filter
def decimal(value, digits=2):
    return "–" if value is None else f"{value:.{digits}f}"


@register.filter
def thousands(value):
    return "–" if value is None else f"{value:,}"
