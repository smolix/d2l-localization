"""fix_tag_tools: edits that older English tags need for a translated build
(part-PDF class check, fonts.emphasis, the PowerPoint fit for CJK and Arabic
script, the version line's \\small), and `l10n strings` seeing the setting
the patch adds."""

import os
import tempfile
import unittest
from pathlib import Path

from l10n import build, config

from . import HAVE_BOOK

TAG = 'en-2026.11.27'
FILES = ('i18n/en.yml', 'tools/i18n.py', 'tools/gen_pdf.py',
         'tools/slides_to_beamer.py', 'tools/build_part_pdfs.py', 'tools/pptx_fit.py',
         'tools/build_date.py', 'tools/fix_latex.py')


def have_tag():
    return HAVE_BOOK and config.git('tag', '--list', TAG).strip() == TAG


@unittest.skipUnless(have_tag(), f'd2l-neu with tag {TAG} not found')
class TestTagPatches(unittest.TestCase):
    def tree(self, tmp):
        wt = Path(tmp)
        for rel in FILES:
            text = config.show(TAG, rel)
            self.assertIsNotNone(text, rel)
            (wt / rel).parent.mkdir(parents=True, exist_ok=True)
            (wt / rel).write_text(text, encoding='utf-8')
        return wt

    def test_patches_apply_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            wt = self.tree(tmp)
            build.fix_tag_tools(wt)
            build.fix_tag_tools(wt)  # a second build of the same worktree
            en = (wt / 'i18n/en.yml').read_text(encoding='utf-8')
            self.assertEqual(en.count('fonts.emphasis:'), 1)
            i18n = (wt / 'tools/i18n.py').read_text(encoding='utf-8')
            self.assertEqual(i18n.count('def latex_locale_preamble'), 1)
            for rel in ('tools/gen_pdf.py', 'tools/slides_to_beamer.py'):
                self.assertIn('latex_locale_preamble()',
                              (wt / rel).read_text(encoding='utf-8'), rel)
            parts = (wt / 'tools/build_part_pdfs.py').read_text(encoding='utf-8')
            self.assertIn(build.DOCCLASS_NEW, parts)
            self.assertNotIn(build.DOCCLASS_OLD, parts)
            fit = (wt / 'tools/pptx_fit.py').read_text(encoding='utf-8')
            self.assertEqual(fit.count('LINE_WIDE = '), 1)
            self.assertIn('def locale_font(slot):', fit)
            bd = (wt / 'tools/build_date.py').read_text(encoding='utf-8')
            self.assertIn(build.SMALL_NEW, bd)
            self.assertNotIn(build.SMALL_OLD, bd)
            fl = (wt / 'tools/fix_latex.py').read_text(encoding='utf-8')
            self.assertEqual(fl.count('def heading_re'), 1)
            self.assertIn('heading_re(*i18n.variants', parts)
            self.assertNotIn("re.escape(r) for r in i18n.variants('pdf.references')", parts)
            self.assertIn('def toc_title(book_tex):', parts)
            self.assertNotIn('contentsname{Table of contents}', parts)
            self.assertEqual(parts.count('def toc_title'), 1)

    def test_wrapped_heading_is_found(self):
        """The patched build_part_pdfs.py finds a references heading that
        pandoc wrapped onto two lines (uk: "Список літератури")."""
        import re
        with tempfile.TemporaryDirectory() as tmp:
            wt = self.tree(tmp)
            build.fix_tag_tools(wt)
            ns = {'re': re}
            src = (wt / 'tools/fix_latex.py').read_text(encoding='utf-8')
            start = src.index('def heading_re')
            exec(src[start:src.index('\n\n\n', start)], ns)
            pat = (r'\\chapter\*\{(?:' + ns['heading_re']('References', 'Список літератури')
                   + r')\}.*?\\begin\{CSLReferences\}\{[^}]*\}\{[^}]*\}\n')
            tex = ('\\chapter*{Список\nлітератури}\\label{x}\n'
                   '\\begin{CSLReferences}{1}{1}\n')
            self.assertIsNotNone(re.search(pat, tex, re.S))

    def test_strings_see_the_patched_setting(self):
        en = config.show(TAG, 'i18n/en.yml')
        self.assertNotIn('fonts.emphasis:', en)
        patched = build.patched_en_yml(en)
        self.assertEqual(patched.count('fonts.emphasis: italic'), 1)
        self.assertEqual(build.patched_en_yml(patched), patched)
        # the same lines the build patch adds
        diff = build.EMPHASIS_PATCH.read_text(encoding='utf-8')
        for line in build.EMPHASIS_LINES.splitlines():
            self.assertIn('+' + line, diff)


if __name__ == '__main__':
    unittest.main()


NEW_TAG = 'en-2026.12.02'


@unittest.skipUnless(HAVE_BOOK and config.git('tag', '--list', NEW_TAG).strip() == NEW_TAG,
                     f'd2l-neu with tag {NEW_TAG} not found')
class TestTagPatchesNewTag(unittest.TestCase):
    def test_fix_tag_tools_idempotent(self):
        """The release-profile tag carries the changes itself; fix_tag_tools
        must find its anchors (or the change) and leave a second run alone."""
        with tempfile.TemporaryDirectory() as tmp:
            wt = Path(tmp)
            for rel in FILES:
                (wt / rel).parent.mkdir(parents=True, exist_ok=True)
                (wt / rel).write_text(config.show(NEW_TAG, rel), encoding='utf-8')
            build.fix_tag_tools(wt)
            once = {rel: (wt / rel).read_text(encoding='utf-8') for rel in FILES}
            build.fix_tag_tools(wt)
            for rel in FILES:
                self.assertEqual((wt / rel).read_text(encoding='utf-8'), once[rel], rel)
            self.assertEqual(once['i18n/en.yml'].count('fonts.emphasis:'), 1)
            self.assertEqual(once['tools/fix_latex.py'].count('def heading_re'), 1)

    def test_korean_keeps_word_spaces(self):
        """xeCJK runs Korean words together unless CJKspace is set; the
        patched i18n.py sets it for ko only."""
        import importlib.util
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            wt = Path(tmp)
            for rel in FILES:
                (wt / rel).parent.mkdir(parents=True, exist_ok=True)
                (wt / rel).write_text(config.show(NEW_TAG, rel), encoding='utf-8')
            build.fix_tag_tools(wt)
            i18n = (wt / 'tools/i18n.py').read_text(encoding='utf-8')
            self.assertEqual(i18n.count('CJKspace=true'), 1)
            spec = importlib.util.spec_from_file_location('tag_i18n', wt / 'tools/i18n.py')
            mod = importlib.util.module_from_spec(spec)
            sys.modules['tag_i18n'] = mod
            try:
                spec.loader.exec_module(mod)
                for code, cjk, want in (('ko', 'Noto Serif CJK KR', True),
                                        ('ja', 'Noto Serif CJK JP', False)):
                    mod.catalog = lambda c=code, f=cjk: {'code': c, 'fonts.pdf.cjk': f}
                    self.assertEqual('CJKspace=true' in mod.latex_cjk_preamble(), want, code)
            finally:
                sys.modules.pop('tag_i18n', None)

    def test_locale_latex(self):
        """Greek capitals lose their accents; Hindi gets the full Devanagari
        fonts; other languages get nothing new."""
        import importlib.util
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            wt = Path(tmp)
            for rel in FILES:
                (wt / rel).parent.mkdir(parents=True, exist_ok=True)
                (wt / rel).write_text(config.show(NEW_TAG, rel), encoding='utf-8')
            build.fix_tag_tools(wt)
            build.fix_tag_tools(wt)
            i18n = (wt / 'tools/i18n.py').read_text(encoding='utf-8')
            self.assertEqual(i18n.count(build.LOCALE_LATEX_MARK), 1)
            self.assertIn("'html body, .d2l-landing {{", i18n)
            self.assertNotIn(build.HTML_FONT_OLD, i18n)
            spec = importlib.util.spec_from_file_location('tag_i18n2', wt / 'tools/i18n.py')
            mod = importlib.util.module_from_spec(spec)
            sys.modules['tag_i18n2'] = mod
            try:
                spec.loader.exec_module(mod)
                for code, want in (('el', 'lang=el'), ('hi', 'Noto Serif Devanagari'),
                                   ('ja', None), ('de', None)):
                    mod.catalog = lambda c=code: {'code': c, 'fonts.pdf.cjk': None,
                                                  'fonts.emphasis': 'italic'}
                    pre = mod.latex_locale_preamble()
                    if want:
                        self.assertIn(want, pre, code)
                    else:
                        self.assertNotIn('l10n build', pre, code)
            finally:
                sys.modules.pop('tag_i18n2', None)

    def test_pptx_devanagari_theme_font(self):
        """A Hindi deck's theme names Mangal for complex script; Japanese and
        Arabic keep what the tag sets."""
        import importlib.util
        import sys
        import types
        with tempfile.TemporaryDirectory() as tmp:
            wt = Path(tmp)
            for rel in FILES:
                (wt / rel).parent.mkdir(parents=True, exist_ok=True)
                (wt / rel).write_text(config.show(NEW_TAG, rel), encoding='utf-8')
            build.fix_tag_tools(wt)
            build.fix_tag_tools(wt)
            fit = (wt / 'tools/pptx_fit.py').read_text(encoding='utf-8')
            self.assertEqual(fit.count(build.PPTX_CS_MARK), 1)
            spec = importlib.util.spec_from_file_location('tag_fit', wt / 'tools/pptx_fit.py')
            mod = importlib.util.module_from_spec(spec)
            sys.modules['tag_fit'] = mod
            try:
                spec.loader.exec_module(mod)
                theme = ('<a:majorFont><a:latin typeface="Arial"/><a:ea typeface=""/>'
                         '<a:cs typeface=""/></a:majorFont><a:minorFont><a:latin typeface="Arial"/>'
                         '<a:ea typeface=""/><a:cs typeface=""/></a:minorFont>')
                for code, extra, want in (('hi', {}, 'Mangal'), ('ja', {}, ''),
                                          ('ar', {'fonts.pdf.arabic': 'Noto Sans Arabic'},
                                           'Noto Sans Arabic')):
                    cat = {'code': code, **extra}
                    mod._i18n = lambda cat=cat: types.SimpleNamespace(catalog=lambda: cat)
                    out = mod._restyle_theme(theme)
                    self.assertEqual(out.count(f'<a:cs typeface="{want}"/>'), 2, code)
            finally:
                sys.modules.pop('tag_fit', None)


class TestFontCmaps(unittest.TestCase):
    def test_greek_aliases_dropped(self):
        """The Greek build's text fonts map Δ, Ω, φ only to the Greek letters."""
        import shutil
        import types
        from fontTools.ttLib import TTFont
        src = Path(os.environ.get('D2L_NEU', '/home/smola/d2l-neu')) / 'static/fonts'
        names = ('SourceSerif4-Regular.ttf', 'SourceSans3-Regular.ttf')
        if not all((src / n).exists() for n in names):
            self.skipTest(f'fonts not found in {src}')
        with tempfile.TemporaryDirectory() as tmp:
            wt = Path(tmp)
            (wt / 'static/fonts').mkdir(parents=True)
            for n in names:
                shutil.copy(src / n, wt / 'static/fonts' / n)
            self.assertEqual(build.fix_font_cmaps(types.SimpleNamespace(code='de'), wt), 0)
            self.assertEqual(build.fix_font_cmaps(types.SimpleNamespace(code='el'), wt), 2)
            self.assertEqual(build.fix_font_cmaps(types.SimpleNamespace(code='el'), wt), 0)
            for n in names:
                cmap = TTFont(wt / 'static/fonts' / n).getBestCmap()
                for cp in (0x2206, 0x2126, 0x03D5):
                    self.assertNotIn(cp, cmap, (n, hex(cp)))
                for cp in (0x0394, 0x03A9, 0x03C6, 0x03BC):
                    self.assertIn(cp, cmap, (n, hex(cp)))
