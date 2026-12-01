"""Localize landing-page UI outside the translation units in the build worktree."""

import html
import json
import re

# The English doubles as the fallback and the template to match. Restrict each
# substitution to its enclosing markup so code, link targets, proper names and
# hand-translated prose retain their original bytes.
STRINGS = {
    'l10n.landing.cover': 'Dive into Deep Learning, second edition, book cover',
    'l10n.landing.basics_cover': 'Cover of Basics, PDF',
    'l10n.landing.advanced_cover': 'Cover of Advanced, PDF',
    'l10n.landing.language_models_cover': 'Cover of Language Models, PDF',
    'l10n.landing.math_cover': 'Cover of Mathematics for Deep Learning, PDF',
    'l10n.landing.map': 'World map with a dot for each university that has taught with the book',
    'l10n.landing.plot': 'Training loss, validation loss and validation accuracy per epoch ({fw})',
    'l10n.landing.caption': 'Training loss, validation loss, and validation accuracy over ten epochs ({fw}).',
    'l10n.landing.read': 'Read this section',
    'l10n.landing.colab': 'Open in Colab',
    'l10n.landing.copied': 'Copied',
    'l10n.landing.confirmed': 'Featuring {n} universities across {countries} countries with linked course pages using the book:',
    'l10n.landing.directory': 'All {n} universities, by country',
}


# Directory headings from the English generator, keyed by ISO 3166-1 code.
COUNTRIES = {
    'DZ': 'Algeria', 'AR': 'Argentina', 'AU': 'Australia',
    'AT': 'Austria', 'BD': 'Bangladesh', 'BE': 'Belgium',
    'BR': 'Brazil', 'CA': 'Canada', 'CL': 'Chile',
    'CN': 'China', 'CO': 'Colombia', 'CY': 'Cyprus',
    'CZ': 'Czech Republic', 'DK': 'Denmark', 'EC': 'Ecuador',
    'EG': 'Egypt', 'FI': 'Finland', 'FR': 'France',
    'DE': 'Germany', 'GH': 'Ghana', 'GR': 'Greece',
    'GT': 'Guatemala', 'HK': 'Hong Kong', 'HU': 'Hungary',
    'IS': 'Iceland', 'IN': 'India', 'ID': 'Indonesia',
    'IR': 'Iran', 'IQ': 'Iraq', 'IE': 'Ireland',
    'IL': 'Israel', 'IT': 'Italy', 'JP': 'Japan',
    'KZ': 'Kazakhstan', 'LU': 'Luxembourg', 'MY': 'Malaysia',
    'MX': 'Mexico', 'MA': 'Morocco', 'NL': 'Netherlands',
    'NG': 'Nigeria', 'NO': 'Norway', 'PK': 'Pakistan',
    'PE': 'Peru', 'PH': 'Philippines', 'PL': 'Poland',
    'PT': 'Portugal', 'QA': 'Qatar', 'RO': 'Romania',
    'RU': 'Russia', 'RW': 'Rwanda', 'SA': 'Saudi Arabia',
    'SG': 'Singapore', 'SK': 'Slovakia', 'SI': 'Slovenia',
    'ZA': 'South Africa', 'KR': 'South Korea', 'SS': 'South Sudan',
    'ES': 'Spain', 'LK': 'Sri Lanka', 'SE': 'Sweden',
    'CH': 'Switzerland', 'TW': 'Taiwan', 'TH': 'Thailand',
    'TN': 'Tunisia', 'TR': 'Turkey', 'UA': 'Ukraine',
    'GB': 'United Kingdom', 'US': 'United States', 'VN': 'Vietnam',
    'ZW': 'Zimbabwe',
}
STRINGS.update({f'l10n.landing.country.{code}': name for code, name in COUNTRIES.items()})


def localize(text, strings):
    changed = {k: strings[k] for k, en in STRINGS.items() if k in strings and strings[k] != en}
    if not changed:
        return text

    def replace(key, before, after, **fields):
        nonlocal text
        full = 'l10n.landing.' + key
        if full not in changed:
            return
        pattern = re.escape(STRINGS[full])
        for field, value_pattern in fields.items():
            pattern = pattern.replace(re.escape('{' + field + '}'), f'(?P<{field}>{value_pattern})')

        def replacement(match):
            value = changed[full].format(**match.groupdict())
            return match['before'] + html.escape(value, quote=True) + match['after']

        text = re.sub(f'(?P<before>{before}){pattern}(?P<after>{after})', replacement, text)

    for key in ('cover', 'basics_cover', 'advanced_cover', 'language_models_cover', 'math_cover', 'map'):
        replace(key, r'<img\b[^<>]*?\balt="', '"')
    replace('plot', r'<img\b[^<>]*?\balt="', '"', fw=r'[^()"<>]+')
    replace('caption', '<figcaption>', r' (?=<a )', fw=r'[^()<>]+')
    replace('read', r'<a href="chapter_[^"<>]+">', '</a>')
    replace('colab', r'<a href="https://colab\.research\.google\.com/[^"<>]+">', '</a>')
    replace('confirmed', '<p class="d2l-uni-confirmed">', '</p>', n=r'\d+', countries=r'\d+')
    replace('directory', '<summary>', '</summary>', n=r'\d+')

    country_names = {name: html.escape(changed['l10n.landing.country.' + code])
                     for code, name in COUNTRIES.items() if 'l10n.landing.country.' + code in changed}
    text = re.sub(r'(<h3 class="d2l-uni-country">)([^<>]+)( <span>)',
                  lambda m: m[1] + country_names.get(m[2], m[2]) + m[3], text)

    if 'l10n.landing.copied' in changed:
        # Restore the button's translated label after the clipboard feedback.
        # JSON quoting plus escaping '<' keeps locale text inside the script.
        feedback = json.dumps(changed['l10n.landing.copied']).replace('<', r'\u003c')
        listener = "btn.addEventListener('click', function () {"
        original = ("var done = function () { btn.textContent = 'Copied'; "
                    "setTimeout(function () { btn.textContent = 'Copy'; }, 1500); };")
        if original in text and listener in text:
            text = text.replace(listener, "var label = btn.textContent;\n    " + listener)
            text = text.replace(original, f"var done = function () {{ btn.textContent = {feedback}; "
                                "setTimeout(function () { btn.textContent = label; }, 1500); };")
    return text
