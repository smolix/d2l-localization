"""Generated and attribute-only content in the landing page at the pinned release."""

import re
import unittest

from l10n import config, landing, scope

from . import HAVE_BOOK


@unittest.skipUnless(HAVE_BOOK, 'English book checkout required')
class TestLanding(unittest.TestCase):
    def test_pinned_landing(self):
        source = config.show('en-2026.11.27', 'index.md')
        if source is None:
            self.skipTest('pinned English release unavailable')
        strings = scope.ui_strings(config.get_language('es'))
        output = landing.localize(source, strings)
        self.assertEqual(landing.localize(source, {}), source)
        self.assertEqual(landing.localize(source, landing.STRINGS), source)
        self.assertEqual(landing.localize(output, strings), output)
        for key in ('cover', 'basics_cover', 'advanced_cover', 'language_models_cover', 'math_cover', 'map'):
            self.assertIn('alt="' + strings['l10n.landing.' + key] + '"', output)
        for fw in ('PyTorch', 'JAX', 'TensorFlow', 'MXNet'):
            self.assertIn('alt="' + strings['l10n.landing.plot'].format(fw=fw) + '"', output)
            self.assertIn('<figcaption>' + strings['l10n.landing.caption'].format(fw=fw), output)
        self.assertEqual(output.count('>Abrir en Colab</a>'), 4)
        self.assertEqual(output.count('>Leer esta sección</a>'), 4)
        self.assertIn('<summary>Las 474 universidades, por país</summary>', output)
        self.assertIn('406 universidades de 65 países:', output)
        self.assertIn('Estados Unidos <span>99</span>', output)
        self.assertIn('btn.textContent = "Copiado";', output)
        for pattern in (r'<pre\b.*?</pre>', r'\b(?:href|src)="[^"]*"', r'<!--.*?-->'):
            self.assertEqual(re.findall(pattern, source, re.S), re.findall(pattern, output, re.S))

    def test_individual_attribute_escaped(self):
        source = '<img alt="Cover of Basics, PDF"><img alt="Cover of Advanced, PDF">'
        self.assertEqual(landing.localize(source, {'l10n.landing.basics_cover': '"A" & B'}),
                         '<img alt="&quot;A&quot; &amp; B"><img alt="Cover of Advanced, PDF">')
