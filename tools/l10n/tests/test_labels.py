"""Quarto's words and the chapter word in the PDFs (labels.py), the hooks in
the tag's gen_pdf.py (applied once, inert without .l10n/labels.json), and the
chapter numbers in the xref.ch form (xref.py)."""

import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

import yaml

from l10n import build, config, labels, rtl, xref

from . import HAVE_BOOK, TempRepo
from .test_rtl import TAG, cfg as rtl_cfg, have_tag

QUARTO_LANGUAGE = labels.quarto_language_dir(config.D2L_NEU)


class TestWords(unittest.TestCase):
    @unittest.skipUnless(QUARTO_LANGUAGE, 'no Quarto in d2l-neu/.venv-build')
    def test_words(self):
        w = labels.words('ja', {'crossref-ch-prefix': '章'}, QUARTO_LANGUAGE)
        self.assertEqual((w['crossref-fig-title'], w['crossref-tbl-title'], w['crossref-eq-prefix'],
                          w['toc-title-document'], w['crossref-ch-prefix']),
                         ('図', '表', '式', '目次', '章'))
        self.assertEqual(list(w), sorted(w))
        self.assertEqual(labels.words('de', {}, QUARTO_LANGUAGE)['crossref-fig-title'], 'Abbildung')
        # no Quarto file (ar): the overrides only
        self.assertEqual(labels.words('ar', {'crossref-fig-title': 'الشكل'}, QUARTO_LANGUAGE),
                         {'crossref-fig-title': 'الشكل'})
        self.assertEqual(labels.words('ja', {}, None), {})

    def test_settings(self):
        self.assertIsNone(labels.settings({'lang': 'en', 'pdf.chapter': 'Chapter'}, None))
        self.assertEqual(labels.settings({'lang': 'de', 'pdf.chapter': 'Kapitel'}, None),
                         {'language': {}, 'chapter': 'Kapitel'})
        s = labels.settings({'lang': 'ar', 'pdf.chapter': 'الفصل',
                             'quarto.crossref-eq-prefix': 'المعادلة'}, None)
        self.assertEqual(s, {'language': {'crossref-eq-prefix': 'المعادلة'}, 'chapter': 'الفصل'})
        # a word with TeX specials is not written into the preamble
        self.assertIsNone(labels.settings({'lang': 'en', 'pdf.chapter': 'a_b'}, None))


JA_YML = ('format:\n  latex:\n    pdf-engine: xelatex\n    include-in-header:\n'
          '      - static/d2l-preamble.tex\n      - static/d2l-i18n-preamble.tex\n'
          '    toc: true\n\nexecute:\n  enabled: false\n')
DE_YML = ('format:\n  latex:\n    pdf-engine: xelatex\n    lang: "de"\n'
          '    include-in-header: static/d2l-preamble.tex\n    toc: true\n')


class TestQuartoYml(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = Path(tempfile.mkdtemp(prefix='l10n-labels-'))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_ja(self):
        c = {'language': {'crossref-fig-title': '図', 'toc-title-document': '目次'},
             'chapter': 'チャプター'}
        yml = labels.quarto_yml(JA_YML, self.tmp, c, babel=False)
        self.assertIn('      - static/d2l-i18n-preamble.tex\n      - static/d2l-l10n-labels.tex\n'
                      '    toc: true\n', yml)
        self.assertTrue(yml.endswith('language:\n  crossref-fig-title: "図"\n'
                                     '  toc-title-document: "目次"\n'))
        self.assertEqual(labels.quarto_yml(yml, self.tmp, c, babel=False), yml)   # idempotent
        tex = (self.tmp / 'static' / 'd2l-l10n-labels.tex').read_text(encoding='utf-8')
        self.assertIn('\\AtBeginDocument{\\renewcommand*\\chaptername{チャプター}}\n', tex)

    def test_de_single_header(self):
        yml = labels.quarto_yml(DE_YML, self.tmp, {'language': {}, 'chapter': 'Kapitel'},
                                babel=False)
        self.assertIn('    include-in-header:\n      - static/d2l-preamble.tex\n'
                      '      - static/d2l-l10n-labels.tex\n    toc: true\n', yml)
        self.assertNotIn('language:', yml)

    def test_babel_replaces_the_rtl_block(self):
        rtl_yml = (JA_YML.replace('xelatex', 'lualatex') +
                   "\n# Quarto's words (figure and table captions) in the language\n"
                   'language:\n  crossref-fig-title: "الشكل"\n')
        c = {'language': {'crossref-eq-prefix': 'المعادلة', 'crossref-fig-title': 'الشكل'},
             'chapter': 'الفصل'}
        yml = labels.quarto_yml(rtl_yml, self.tmp, c)        # babel from the engine
        self.assertEqual(yml.count('language:'), 1)
        self.assertIn('language:\n  crossref-eq-prefix: "المعادلة"\n  crossref-fig-title: "الشكل"\n',
                      yml)
        self.assertNotIn('d2l-l10n-labels.tex', yml)          # babel sets the caption names
        self.assertFalse((self.tmp / 'static' / 'd2l-l10n-labels.tex').exists())


class TestSpanishOperators(TempRepo):
    def test_pdf_language_selects_operator_names_once(self):
        lang = config.get_language('ja')
        lang.root.mkdir()
        wt = self.tmp / 'wt'
        preamble = wt / 'static' / 'd2l-preamble.tex'
        preamble.parent.mkdir(parents=True)
        original = '% book preamble\n'
        preamble.write_text(original)
        locale = lang.root / 'strings.yml'
        # A locale may select Spanish for the site only.
        locale.write_text('lang: es\npdf.lang: null\n')
        build.setup_labels(lang, wt)
        self.assertEqual(preamble.read_text(), original)
        locale.write_text('lang: es\npdf.lang: es\n')
        build.setup_labels(lang, wt)
        build.setup_labels(lang, wt)
        expected = r'\AtBeginDocument{\ifdefined\unaccentedoperators\unaccentedoperators\fi}'
        self.assertEqual(preamble.read_text(), original + '\n' + expected + '\n')


class TestChapterLabel(unittest.TestCase):
    TEX = ('\\documentclass{book}\n\\usepackage{x}\n% before \\begin{document}. (a comment)\n'
           '\\begin{document}\n\\chapter{A}\n')

    def test_rewrite(self):
        c = {'templates': {'ch': '第 {n} 章', 'sec': '{n} 節'}, 'html_words': {}, 'tex_words': {}}
        out, done = xref.rewrite_chapter_label(self.TEX, c)
        self.assertTrue(done)
        self.assertIn('\\patchcmd{\\@makechapterhead}{\\@chapapp\\space \\thechapter}'
                      '{第~\\thechapter~章}', out)
        self.assertIn('{第~\\thechapter~章\\ \\ }', out)
        self.assertEqual(out.index(xref.CHAPTER_MARK) + len(xref.chapter_tex('第 {n} 章')),
                         out.index('\\begin{document}\n'))
        self.assertEqual(xref.rewrite_chapter_label(out, c), (out, False))      # once
        # a number-last template keeps book.cls's period in the running head
        self.assertIn('{الفصل~\\thechapter. \\ }', xref.chapter_tex('الفصل {n}'))
        # sections only: nothing
        c['templates'].pop('ch')
        self.assertEqual(xref.rewrite_chapter_label(self.TEX, c), (self.TEX, False))

    @unittest.skipUnless(shutil.which('xelatex'), 'no xelatex')
    def test_compiles(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            body = ('\\documentclass[twoside]{book}\n\\begin{document}\n\\mainmatter\n'
                    '\\chapter{Intro}\n\\section{A}\nx\\newpage y\\newpage z\n\\end{document}\n')
            c = {'templates': {'ch': 'Kap. {n}'}, 'html_words': {}, 'tex_words': {}}
            (Path(tmp) / 't.tex').write_text(xref.rewrite_chapter_label(body, c)[0])
            subprocess.run(['xelatex', '-interaction=nonstopmode', 't.tex'], cwd=tmp,
                           capture_output=True)
            log = (Path(tmp) / 't.log').read_text(errors='replace')
            self.assertNotIn('not in the xref.ch form', log)
            if shutil.which('pdftotext'):
                text = subprocess.run(['pdftotext', 't.pdf', '-'], cwd=tmp, capture_output=True,
                                      text=True).stdout
                self.assertIn('Kap. 1', text)
                self.assertIn('KAP. 1. INTRO', text.replace('\xa0', ' '))


@unittest.skipUnless(have_tag(), f'needs d2l-neu with tag {TAG}')
class TestHooks(TempRepo):
    def tree(self):
        wt = self.tmp / 'wt'
        wt.mkdir()
        tar = subprocess.run(['git', 'archive', TAG, 'tools', 'i18n', 'static/d2l-preamble.tex',
                              '_quarto.yml'], cwd=config.D2L_NEU, capture_output=True, check=True)
        subprocess.run(['tar', '-x', '-C', str(wt)], input=tar.stdout, check=True)
        build.fix_tag_tools(wt)
        return wt

    def write_yml(self, wt, lang, locale=None):
        dst = wt / 'out'
        shutil.rmtree(dst, ignore_errors=True)
        (dst / 'static').mkdir(parents=True)
        shutil.copy(wt / 'static' / 'd2l-preamble.tex', dst / 'static')
        env = dict(os.environ, D2L_LANG=lang)
        env.pop('D2L_LOCALE_FILE', None)
        if locale:
            env['D2L_LOCALE_FILE'] = str(locale)
        subprocess.run([sys.executable, '-c',
                        'import sys; sys.path.insert(0, "tools"); from pathlib import Path; '
                        'import gen_pdf; gen_pdf._write_quarto_yml(Path("out"), "pytorch", '
                        '["chapter_x/a.md"])'], cwd=wt, env=env, check=True,
                       capture_output=True)
        return (dst / '_quarto.yml').read_text(encoding='utf-8')

    def ja_locale(self):
        p = self.tmp / 'ja.yml'
        p.write_text('code: ja\nlang: ja\nfonts.pdf.cjk: Noto Serif CJK JP\n'
                     'pdf.chapter: チャプター\n', encoding='utf-8')
        return p

    def test_once_and_inert(self):
        wt = self.tree()
        before = {lang: self.write_yml(wt, lang, self.ja_locale() if lang == 'ja' else None)
                  for lang in ('en', 'ja')}
        self.assertNotIn('language:', before['ja'])          # the tag's PDF: English words
        for _ in range(2):                                    # a second build of the worktree
            build.scopes.apply_patches(wt, [e for e in build.labels_edits() if build.LABELS_MARK
                                            not in (wt / e[0]).read_text(encoding='utf-8')])
        self.assertEqual((wt / 'tools/gen_pdf.py').read_text(encoding='utf-8')
                         .count(build.LABELS_MARK), 4)
        for lang, yml in before.items():                      # no .l10n/labels.json: as before
            self.assertEqual(self.write_yml(wt, lang, self.ja_locale() if lang == 'ja' else None),
                             yml, lang)

    def test_setup_ja(self):
        wt = self.tree()
        ja = config.get_language('ja')
        ja.root.mkdir(parents=True)
        (ja.root / 'strings.yml').write_text('code: ja\nlang: ja\npdf.chapter: チャプター\n'
                                             'quarto.crossref-ch-prefix: 章\n', encoding='utf-8')
        c = build.setup_labels(ja, wt)
        self.assertEqual(c['chapter'], 'チャプター')
        self.assertEqual(c['language']['crossref-ch-prefix'], '章')
        self.assertTrue((wt / '.l10n/labels.py').exists())
        self.assertEqual(build.setup_labels(ja, wt), c)       # once
        yml = self.write_yml(wt, 'ja', self.ja_locale())
        self.assertIn('\nlanguage:\n', yml)
        self.assertIn('  crossref-ch-prefix: "章"\n', yml)
        self.assertIn('      - static/d2l-l10n-labels.tex\n', yml)
        self.assertIn('\\chaptername{チャプター}',
                      (wt / 'out/static/d2l-l10n-labels.tex').read_text(encoding='utf-8'))
        # English strings: no settings, the hooks stay inert
        (ja.root / 'strings.yml').write_text('code: ja\nlang: en\n', encoding='utf-8')
        self.assertIsNone(build.setup_labels(ja, wt))
        self.assertFalse((wt / '.l10n/labels.json').exists())
        self.assertNotIn('language:', self.write_yml(wt, 'ja', self.ja_locale()))

    def test_with_rtl(self):
        """Arabic: the RTL hook writes its language block first; the labels
        hook replaces it with the complete one and adds no \\chaptername."""
        wt = self.tree()
        build.patch_rtl_hooks(wt)
        (wt / '.l10n').mkdir()
        (wt / '.l10n' / 'rtl.json').write_text(json.dumps(rtl_cfg()), encoding='utf-8')
        shutil.copy(rtl.__file__, wt / '.l10n' / 'rtl.py')
        build.scopes.apply_patches(wt, build.labels_edits())
        (wt / '.l10n' / 'labels.json').write_text(json.dumps(
            {'language': {'crossref-eq-prefix': 'المعادلة', 'crossref-fig-title': 'الشكل'},
             'chapter': 'الفصل'}, ensure_ascii=False), encoding='utf-8')
        shutil.copy(labels.__file__, wt / '.l10n' / 'labels.py')
        locale = self.tmp / 'ar.yml'
        locale.write_text('code: ar\nlang: ar\ndir: rtl\nquarto.crossref-fig-title: الشكل\n',
                          encoding='utf-8')
        yml = self.write_yml(wt, 'ar', locale)
        self.assertEqual(yml.count('\nlanguage:\n'), 1)
        self.assertIn('  crossref-eq-prefix: "المعادلة"\n', yml)
        self.assertNotIn('d2l-l10n-labels', yml)
        self.assertIn('\\csname tagsleft@true\\endcsname\n',
                      (wt / 'out/static/d2l-rtl-preamble.tex').read_text(encoding='utf-8'))

    def test_native_tag(self):
        wt = self.tree()
        i18n_py = wt / 'tools' / 'i18n.py'
        i18n_py.write_text(i18n_py.read_text(encoding='utf-8') + '\n\ndef quarto_words():\n'
                           '    return {}\n', encoding='utf-8')
        ja = config.get_language('ja')
        ja.root.mkdir(parents=True)
        (ja.root / 'strings.yml').write_text('code: ja\nlang: ja\npdf.chapter: 章\n',
                                             encoding='utf-8')
        self.assertIsNone(build.setup_labels(ja, wt))
        self.assertNotIn(build.LABELS_MARK, (wt / 'tools/gen_pdf.py').read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
