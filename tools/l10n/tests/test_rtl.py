"""Right-to-left PDFs and Beamer decks (rtl.py): the settings, the LaTeX
preambles, the PDF _quarto.yml, the PowerPoint pass, the strings.yml keys and
the hooks in the tag's tools (applied once, inert without .l10n/rtl.json)."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import yaml

from l10n import build, config, rtl, scope
from l10n.build import strings

from . import HAVE_BOOK, TempRepo

TAG = 'en-2026.11.27'
AR = {'dir': 'rtl', 'fonts.pdf.arabic': 'Noto Naskh Arabic',
      'fonts.pdf.arabic_sans': 'Noto Sans Arabic'}
FILES = {'Noto Naskh Arabic': {'dir': '/f/', 'upright': 'Naskh-Regular.ttf',
                               'bold': 'Naskh-Bold.ttf'},
         'Noto Sans Arabic': {'dir': '/f/', 'upright': 'Sans-Regular.ttf'}}
LATIN = {'rm': ('SourceSerif4', ['Path=static/fonts/', 'Extension=.ttf', 'UprightFont=*-Regular',
                                 'BoldFont=*-Bold', 'ItalicFont=*-Italic']),
         'sf': ('SourceSans3', ['Path=static/fonts/', 'Extension=.ttf', 'UprightFont=*-Regular']),
         'tt': ('Inconsolata', ['Path=static/fonts/', 'Extension=.ttf', 'UprightFont=*-Regular',
                                'Scale=0.9'])}


def cfg():
    c = rtl.config(AR, 'ar')
    c['files'] = FILES
    return c


def have_tag():
    return HAVE_BOOK and config.git('tag', '--list', TAG).strip() == TAG


class TestConfig(unittest.TestCase):
    def test_off(self):
        self.assertIsNone(rtl.config({}, 'ar'))
        self.assertIsNone(rtl.config({'dir': 'ltr', 'fonts.pdf.cjk': 'Noto Serif CJK JP'}, 'ja'))
        self.assertIsNone(rtl.config({'fonts.pdf.arabic': None}, 'ar'))

    def test_on(self):
        self.assertEqual(rtl.config(AR, 'ar'),
                         {'engine': 'lualatex', 'babel': 'arabic', 'rm': 'Noto Naskh Arabic',
                          'sf': 'Noto Sans Arabic'})
        one = rtl.config({'dir': 'rtl', 'fonts.pdf.arabic': 'Amiri'}, 'fa')
        self.assertEqual((one['babel'], one['rm'], one['sf']), ('persian', 'Amiri', 'Amiri'))

    def test_broken(self):
        for flat, code in ((dict(AR, **{'fonts.pdf.arabic': ''}), 'ar'),
                           (dict(AR, **{'fonts.pdf.arabic_sans': 3}), 'ar'),
                           (AR, 'de'),                                  # no babel language
                           (dict(AR, dir='ltr'), 'ar'),
                           (dict(AR, **{'fonts.pdf.cjk': 'Noto Serif CJK JP'}), 'ar')):
            with self.assertRaises(ValueError, msg=repr((flat, code))):
                rtl.config(flat, code)


class TestLatex(unittest.TestCase):
    def test_book(self):
        tex = rtl.book_preamble(cfg(), LATIN)
        for line in ('\\usepackage[bidi=basic,layout=tabular.lists.graphics.captions,'
                     'provide=*]{babel}\n',
                     '\\babelprovide[main,import,onchar=ids fonts]{arabic}\n',
                     '\\babelfont{rm}[Path=static/fonts/,Extension=.ttf,UprightFont=*-Regular,'
                     'BoldFont=*-Bold,ItalicFont=*-Italic,RawFeature={fallback=d2lfb}]{SourceSerif4}\n',
                     '\\babelfont[arabic]{rm}[Path=/f/,BoldFont=Naskh-Bold.ttf,Renderer=HarfBuzz,'
                     'RawFeature={fallback=d2lfbrm}]{Naskh-Regular.ttf}\n',
                     '\\babelfont[arabic]{tt}[Path=/f/,Renderer=HarfBuzz,'
                     'RawFeature={fallback=d2lfbsf}]{Sans-Regular.ttf}\n',
                     '\\setmathrm[Path=static/fonts/,Extension=.ttf,UprightFont=*-Regular,'
                     'BoldFont=*-Bold,ItalicFont=*-Italic]{SourceSerif4}\n',
                     '\\AtBeginEnvironment{Shaded}{\\selectlanguage{english}}\n',
                     '\\babelprovide[import,onchar=ids fonts,hyphenrules=nohyphenation]{english}\n',
                     '\\renewcommand{\\texttt}[1]{\\ifmmode\\dtlrtltexttt{#1}\\else'
                     '\\foreignlanguage{english}{\\dtlrtltexttt{#1}}\\fi}\n'):
            self.assertIn(line, tex)
        self.assertIn("'./static/fonts/SourceSerif4-Regular.ttf', './static/fonts/DejaVuSans",
                      tex)                       # the Arabic serif falls back to the Latin one
        self.assertNotIn('XeTeX', tex)

    def test_by_name_without_files(self):
        c = rtl.config(AR, 'ar')
        tex = rtl.book_preamble(c, LATIN)
        self.assertIn('\\babelfont[arabic]{rm}[Renderer=HarfBuzz,RawFeature={fallback=d2lfbrm}]'
                      '{Noto Naskh Arabic}\n', tex)

    def test_directlua_is_plain(self):
        # TeX reads \directlua's argument first: no comment, parameter or
        # active characters, no control sequences
        for tex in (rtl.book_preamble(cfg(), LATIN), rtl.beamer_preamble(cfg())):
            lua = tex[tex.index('\\directlua{') + len('\\directlua{'):]
            lua = lua[:lua.index('\n}\n')]
            for ch in '#%~\\':
                self.assertNotIn(ch, lua)
            self.assertIn("'lmsans10-regular.otf'", lua)      # chains never empty

    def test_beamer(self):
        tex = rtl.beamer_preamble(cfg())
        # Latin runs switch the language only; node mode; the sans for \\rmfamily
        self.assertIn('\\babelprovide[import,onchar=ids,hyphenrules=nohyphenation]{english}\n', tex)
        self.assertNotIn('HarfBuzz', tex)
        self.assertNotIn('Naskh', tex)
        feats = ('UprightFeatures={RawFeature={fallback=d2lfbsf}},'
                 'BoldFeatures={RawFeature={fallback=d2lfbsfbf}}')
        self.assertIn('\\IfFileExists{/f/Sans-Regular.ttf}%\n', tex)
        self.assertIn('{\\babelfont[arabic]{rm}[' + feats + ']{Noto Sans Arabic}}\n',
                      tex)                                     # elsewhere: by name
        self.assertIn("add_fallback('d2lfbsfbf', chain({'SourceSans3-Bold.ttf'", tex)
        self.assertIn('\\IfFontExistsTF{SourceSans3-Regular.ttf}', tex)
        self.assertIn('\\AtBeginEnvironment{Output}{\\selectlanguage{english}}\n', tex)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'rtl.json').write_text(json.dumps(cfg()), encoding='utf-8')
            self.assertEqual(rtl.engine(Path(tmp) / 'rtl.json'), 'lualatex')

    def test_beamer_scale(self):
        sans = scope_resolve('Noto Sans Arabic')
        latin = config.D2L_NEU / 'static' / 'fonts' / 'SourceSans3-Regular.ttf'
        if not sans or not latin.exists():
            self.skipTest('Noto Sans Arabic or d2l-neu static/fonts/SourceSans3 missing')
        try:
            import PIL  # noqa: F401  (the build venv has it; a bare python3 may not)
        except ImportError:
            self.assertIsNone(rtl.match_scale(sans, latin))
            self.skipTest('Pillow not installed')
        # alef 0.714 em against Source Sans 3's capitals 0.660 em
        self.assertEqual(rtl.match_scale(sans, latin), 0.92)
        self.assertIsNone(rtl.match_scale(latin, latin))
        self.assertIsNone(rtl.match_scale('/nonexistent.ttf', latin))
        self.assertNotIn('Scale=', rtl.beamer_preamble(cfg()).replace('Scale=0.9]', ''))

    @unittest.skipUnless(have_tag(), f'd2l-neu with tag {TAG} not found')
    def test_luatex_preamble(self):
        text = config.show(TAG, 'static/d2l-preamble.tex')
        out = rtl.luatex_preamble(text)
        self.assertIn('\\XeTeXinterchartokenstate=1', text)
        self.assertNotIn('XeTeX', out.replace('% (XeTeX font fallback', ''))
        for keep in ('\\usepackage{fvextra}', '\\usepackage{mathtools}',
                     '\\setcounter{tocdepth}{1}', '\\AtBeginEnvironment{longtable}'):
            self.assertIn(keep, out)
        with self.assertRaises(ValueError):
            rtl.luatex_preamble('\\usepackage{fvextra}\n')
        with self.assertRaises(ValueError):
            rtl.luatex_preamble(text + '\\XeTeXlinebreaklocale "ar"\n')


def scope_resolve(name):
    """The upright file of an installed font family, or None."""
    try:
        r = subprocess.run(['fc-match', '-f', '%{file}|%{family}', name],
                           capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    path, fam = r.stdout.split('|', 1)
    return path if name.lower() in fam.lower() else None


class TestPptx(unittest.TestCase):
    def test_theme(self):
        theme = ('<a:majorFont><a:latin typeface="Calibri"/><a:ea typeface=""/>'
                 '<a:cs typeface=""/></a:majorFont><a:minorFont><a:latin typeface="Calibri"/>'
                 '<a:cs typeface=""/></a:minorFont>')
        out = rtl.rtl_pptx_theme(theme, 'Noto Sans Arabic')
        self.assertEqual(out.count('<a:cs typeface="Noto Sans Arabic"/>'), 2)
        self.assertIn('<a:ea typeface=""/>', out)
        self.assertEqual(rtl.rtl_pptx_theme(out, 'Other'), out)   # a named font stays
        self.assertEqual(rtl.rtl_pptx_theme(theme, None), theme)

    def test_xml(self):
        x = ('<a:p><a:pPr lvl="0" /><a:r><a:t>سبب </a:t></a:r><a:r><a:t>inv(X)</a:t></a:r></a:p>'
             '<a:p><a:pPr marL="0"><a:buNone /></a:pPr><a:r><a:t>X = 1</a:t></a:r></a:p>'
             '<a:p><a:r><a:t>مثال</a:t></a:r></a:p>'
             '<a:p><a:pPr algn="ctr"/><a:r><a:t>مثال</a:t></a:r></a:p>')
        out = rtl.rtl_pptx_xml(x)
        self.assertEqual(out, x.replace('<a:pPr lvl="0" />', '<a:pPr lvl="0" rtl="1" algn="r"/>')
                         .replace('<a:p><a:r><a:t>مثال', '<a:p><a:pPr rtl="1" algn="r"/><a:r><a:t>مثال')
                         .replace('<a:pPr algn="ctr"/>', '<a:pPr algn="ctr" rtl="1"/>'))
        self.assertEqual(rtl.rtl_pptx_xml(out), out)

    def test_code_ltr(self):
        mono = '<a:rPr sz="1000"><a:latin typeface="Consolas" /></a:rPr>'
        lre, pdf = '‪', '‬'
        x = ('<p:txBody>'
             # inline code in Arabic text: embedded left to right, code font for digits
             '<a:p><a:pPr lvl="0"/><a:r><a:rPr /><a:t>بالشكل </a:t></a:r>'
             f'<a:r>{mono}<a:t>(256, 1, 28)</a:t></a:r></a:p>'
             # a list item of inline code only: joins the right-to-left list
             '<a:p><a:pPr lvl="0"><a:buAutoNum type="arabicPeriod" /></a:pPr>'
             f'<a:r>{mono}<a:t>x[:64, ::2]</a:t></a:r></a:p>'
             # a code block (code font only, no bullet) stays, Arabic comment or not
             '<a:p><a:pPr marL="0"><a:lnSpc><a:spcPts val="1062"/></a:lnSpc><a:buNone /></a:pPr>'
             f'<a:r>{mono}<a:t>y = f(x)  # تعليق</a:t></a:r></a:p>'
             # display math and an empty paragraph stay
             '<a:p><a:pPr><a:buNone /></a:pPr><a14:m><m:oMathPara><m:r><m:t>x</m:t></m:r>'
             '</m:oMathPara></a14:m></a:p><a:p><a:pPr lvl="0"/></a:p>'
             '</p:txBody>'
             # a body without right-to-left text stays
             f'<a:tc><a:txBody><a:p><a:r>{mono}<a:t>f(1)</a:t></a:r></a:p></a:txBody></a:tc>')
        out = rtl.rtl_pptx_xml(x)
        paras, before = rtl.PARA.findall(out), rtl.PARA.findall(x)
        self.assertIn('<a:latin typeface="Consolas" /><a:cs typeface="Consolas" /></a:rPr>'
                      f'<a:t>{lre}(256, 1, 28){pdf}</a:t>', paras[0])
        self.assertIn('<a:pPr lvl="0" rtl="1" algn="r"/>', paras[0])
        self.assertIn('rtl="1"', paras[1])
        self.assertIn(f'<a:t>{lre}x[:64, ::2]{pdf}</a:t>', paras[1])
        for i in (2, 3, 4, 5):
            self.assertEqual(paras[i], before[i])
        self.assertEqual(rtl.rtl_pptx_xml(out), out)
        latin = x.replace('بالشكل', 'shape').replace('تعليق', 'note')
        self.assertEqual(rtl.rtl_pptx_xml(latin), latin)        # no right-to-left text

    def test_fallback_follows_choice(self):
        # an inline-math list item turns; a display equation, plain text in
        # the Fallback, stays as its Choice counterpart does
        choice = ('<mc:Choice Requires="a14"><p:txBody>'
                  '<a:p><a:r><a:t>نص</a:t></a:r></a:p>'
                  '<a:p><a:pPr lvl="1" /><a14:m><m:oMath><m:r><m:t>x=1</m:t></m:r></m:oMath></a14:m></a:p>'
                  '<a:p><a:pPr lvl="0" /><a14:m><m:oMathPara><m:r><m:t>y=2</m:t></m:r>'
                  '</m:oMathPara></a14:m></a:p></p:txBody></mc:Choice>')
        fallback = ('<mc:Fallback><p:txBody><a:p><a:r><a:t>نص</a:t></a:r></a:p>'
                    '<a:p><a:pPr lvl="1" /><a:r><a:rPr/><a:t>x=1</a:t></a:r></a:p>'
                    '<a:p><a:pPr lvl="0" /><a:r><a:rPr/><a:t>y=2</a:t></a:r></a:p>'
                    '</p:txBody></mc:Fallback>')
        out = rtl.rtl_pptx_xml(f'<mc:AlternateContent>{choice}{fallback}</mc:AlternateContent>')
        cut = out.index('<mc:Fallback>')
        ch, fb = rtl.PARA.findall(out[:cut]), rtl.PARA.findall(out[cut:])
        self.assertIn('rtl="1"', ch[1])
        self.assertNotIn('rtl="1"', ch[2])
        self.assertIn('<a:pPr lvl="1" rtl="1" algn="r"/>', fb[1])
        self.assertIn('<a:t>‪x=1‬</a:t>', fb[1])
        self.assertEqual(fb[2], rtl.PARA.findall(fallback)[2])

    def test_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'd.pptx'
            slide = '<p:sld><a:p><a:r><a:t>مثال</a:t></a:r></a:p></p:sld>'
            theme = '<a:minorFont><a:latin typeface="Calibri"/><a:cs typeface=""/></a:minorFont>'
            with zipfile.ZipFile(p, 'w') as z:
                z.writestr('ppt/slides/slide1.xml', slide)
                z.writestr('ppt/notesSlides/notesSlide1.xml', slide)
                z.writestr('ppt/theme/theme1.xml', theme)
            rtl.rtl_pptx(p, cfg())
            with zipfile.ZipFile(p) as z:
                self.assertIn('rtl="1"', z.read('ppt/slides/slide1.xml').decode())
                self.assertEqual(z.read('ppt/notesSlides/notesSlide1.xml').decode(), slide)
                self.assertIn('<a:cs typeface="Noto Sans Arabic"/>',
                              z.read('ppt/theme/theme1.xml').decode())
            self.assertEqual(sorted(x.name for x in Path(tmp).iterdir()), ['d.pptx'])


class ArRepo(TempRepo):
    languages = TempRepo.languages.replace(
        'old_editions:',
        '  - {code: ar, locale: ar, name: العربية, bucket: d2l-ar, hosts: [ar.d2l.ai], '
        'dir: rtl, pinned: null, forum: english}\nold_editions:')


class TestStrings(ArRepo):
    EN = ('code: en\nlang: en\ndir: ltr\nfonts.pdf.cjk: null\nfonts.pdf.cjk_sans: null\n'
          'fonts.pdf.cjk_mono: null\nnav.slides: Slides\n')

    def test_patched_en_yml(self):
        once = build.patched_en_yml(self.EN)
        self.assertEqual(once.count('fonts.pdf.arabic: null'), 1)
        self.assertEqual(once.count('fonts.emphasis: italic'), 1)
        self.assertLess(once.index('fonts.pdf.arabic:'), once.index('fonts.emphasis:'))
        self.assertEqual(build.patched_en_yml(once), once)

    def test_strings_keep_the_fonts(self):
        en = self.tmp / 'en.yml'
        en.write_text(build.patched_en_yml(self.EN), encoding='utf-8')
        ar = config.get_language('ar')
        path, added, _, _ = strings(ar, en_file=en)
        data = yaml.safe_load(path.read_text(encoding='utf-8'))
        self.assertEqual((data['fonts.pdf.arabic'], data['fonts.pdf.arabic_sans']),
                         ('Noto Naskh Arabic', 'Noto Sans Arabic'))      # FONT_DEFAULTS
        self.assertEqual(scope.rtl_settings(ar)['rm'], 'Noto Naskh Arabic')
        ja = config.get_language('ja')
        path, _, _, _ = strings(ja, en_file=en)
        self.assertIsNone(yaml.safe_load(path.read_text(encoding='utf-8'))['fonts.pdf.arabic'])
        self.assertIsNone(scope.rtl_settings(ja))

    def test_locale_file_for_the_tag(self):
        ar = config.get_language('ar')
        ar.root.mkdir(parents=True)
        (ar.root / 'strings.yml').write_text(
            'dir: rtl\nnav.slides: الشرائح\nfonts.pdf.arabic: "Noto Naskh Arabic"\n',
            encoding='utf-8')
        wt = self.tmp / 'wt'
        (wt / 'i18n').mkdir(parents=True)
        (wt / 'i18n' / 'en.yml').write_text(self.EN, encoding='utf-8')
        flat = yaml.safe_load(scope.build_locale_file(ar, wt).read_text(encoding='utf-8'))
        self.assertNotIn('fonts.pdf.arabic', flat)                       # the tag lacks it
        self.assertEqual(flat['nav.slides'], 'الشرائح')
        (wt / 'i18n' / 'en.yml').write_text(build.patched_en_yml(self.EN), encoding='utf-8')
        self.assertEqual(scope.build_locale_file(ar, wt), (ar.root / 'strings.yml').resolve())

    def test_broken_settings_fail(self):
        ar = config.get_language('ar')
        ar.root.mkdir(parents=True)
        (ar.root / 'strings.yml').write_text('dir: ltr\nfonts.pdf.arabic: Amiri\n', encoding='utf-8')
        with self.assertRaises(config.L10nError):
            scope.rtl_settings(ar)
        wt = self.tmp / 'wt'
        (wt / '.l10n').mkdir(parents=True)
        with self.assertRaises(config.L10nError):
            build.setup_rtl(ar, wt)


@unittest.skipUnless(have_tag(), f'd2l-neu with tag {TAG} not found')
class TestHooks(ArRepo):
    """The hooks on the tag's own tools."""

    def tree(self):
        wt = self.tmp / 'wt'
        wt.mkdir()
        tar = subprocess.run(['git', 'archive', TAG, 'tools', 'i18n', 'static/d2l-preamble.tex',
                              '_quarto.yml', 'references.qmd'], cwd=config.D2L_NEU,
                             capture_output=True, check=True)
        subprocess.run(['tar', '-x', '-C', str(wt)], input=tar.stdout, check=True)
        build.fix_tag_tools(wt)
        return wt

    def write_yml(self, wt, lang, locale=None):
        """gen_pdf.py's PDF _quarto.yml (and preambles) for `lang`."""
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

    def test_once_and_inert(self):
        wt = self.tree()
        before = {lang: self.write_yml(wt, lang) for lang in ('en', 'ja')}
        build.patch_rtl_hooks(wt)
        build.patch_rtl_hooks(wt)                # a second build of the same worktree
        for rel, n in (('tools/build_one_pdf.sh', 1), ('tools/gen_pdf.py', 5),
                       ('tools/build_part_pdfs.py', 3), ('tools/slides_to_beamer.py', 4),
                       ('tools/slides_to_pptx.py', 5)):
            text = (wt / rel).read_text(encoding='utf-8')
            self.assertEqual(text.count(build.RTL_MARK), n, rel)
            self.assertNotIn("['xelatex'", text, rel)
        sh = (wt / 'tools/build_one_pdf.sh').read_text(encoding='utf-8')
        self.assertEqual(sh.count('"$engine" -interaction=nonstopmode'), 3)
        self.assertNotIn('\nxelatex ', sh)
        for lang, yml in before.items():          # no .l10n/rtl.json: nothing changes
            self.assertEqual(self.write_yml(wt, lang), yml, lang)
        engine = sh[:sh.index(build.RTL_MARK)] + '\necho "$engine"\n'   # the script's head
        run = lambda: subprocess.run(['bash', '-c', engine, 'x', 'pytorch'], cwd=wt,
                                     capture_output=True, text=True).stdout.strip()
        self.assertEqual(run(), 'xelatex')
        (wt / '.l10n').mkdir()
        (wt / '.l10n' / 'rtl.json').write_text(json.dumps(cfg()), encoding='utf-8')
        shutil.copy(rtl.__file__, wt / '.l10n' / 'rtl.py')
        self.assertEqual(run(), 'lualatex')

    def test_arabic_yml(self):
        wt = self.tree()
        build.patch_rtl_hooks(wt)
        (wt / '.l10n').mkdir()
        (wt / '.l10n' / 'rtl.json').write_text(json.dumps(cfg()), encoding='utf-8')
        shutil.copy(rtl.__file__, wt / '.l10n' / 'rtl.py')
        locale = self.tmp / 'ar.yml'
        locale.write_text('code: ar\nlang: ar\ndir: rtl\nfonts.emphasis: bold\n'
                          'quarto.crossref-fig-title: الشكل\n', encoding='utf-8')
        yml = self.write_yml(wt, 'ar', locale)
        self.assertIn('    pdf-engine: lualatex\n', yml)
        for gone in ('mainfont', 'sansfont', 'monofont', '    dir: rtl', 'static/d2l-preamble.tex'):
            self.assertNotIn(gone, yml)
        self.assertIn('    include-in-header:\n      - static/d2l-rtl-preamble.tex\n'
                      '      - static/d2l-preamble-luatex.tex\n'
                      '      - static/d2l-i18n-preamble.tex\n', yml)       # bold emphasis
        self.assertIn('language:\n  crossref-fig-title: "الشكل"\n', yml)
        static = wt / 'out' / 'static'
        pre = (static / 'd2l-rtl-preamble.tex').read_text(encoding='utf-8')
        self.assertIn('{SourceSerif4}\n', pre)
        self.assertIn('{Naskh-Regular.ttf}\n', pre)
        self.assertIn('\\setlocalecaption{arabic}{figure}{الشكل}\n', pre)
        self.assertNotIn('XeTeX', (static / 'd2l-preamble-luatex.tex').read_text(encoding='utf-8')
                         .replace('% (XeTeX font fallback', ''))

    def test_setup(self):
        wt = self.tree()
        ja = config.get_language('ja')
        self.assertIsNone(build.setup_rtl(ja, wt))
        self.assertFalse((wt / '.l10n' / 'rtl.json').exists())
        self.assertNotIn(build.RTL_MARK, (wt / 'tools/gen_pdf.py').read_text(encoding='utf-8'))
        ar = config.get_language('ar')
        ar.root.mkdir(parents=True)
        (ar.root / 'strings.yml').write_text('dir: rtl\nfonts.pdf.arabic: "No Such Font 123"\n',
                                             encoding='utf-8')
        if shutil.which('lualatex'):
            with self.assertRaises(config.L10nError):           # not installed
                build.setup_rtl(ar, wt)
        if shutil.which('lualatex') and rtl.resolve('Noto Naskh Arabic'):
            (ar.root / 'strings.yml').write_text('dir: rtl\nfonts.pdf.arabic: Noto Naskh Arabic\n',
                                                 encoding='utf-8')
            c = build.setup_rtl(ar, wt)
            self.assertEqual(json.loads((wt / '.l10n/rtl.json').read_text(encoding='utf-8')), c)
            self.assertTrue(c['files']['Noto Naskh Arabic']['upright'].endswith('.ttf'))
            self.assertTrue((wt / '.l10n/rtl.py').exists())
            # a tag with the settings of its own: no hooks needed, none kept
            en = wt / 'i18n' / 'en.yml'
            en.write_text(build.patched_en_yml(en.read_text(encoding='utf-8')), encoding='utf-8')
            self.assertIsNone(build.setup_rtl(ar, wt))
            self.assertFalse((wt / '.l10n/rtl.json').exists())

    def css(self, wt, lang, locale=None):
        """The tag's head-include extras and deck CSS for `lang`."""
        env = dict(os.environ, D2L_LANG=lang)
        env.pop('D2L_LOCALE_FILE', None)
        if locale:
            env['D2L_LOCALE_FILE'] = str(locale)
        r = subprocess.run([sys.executable, '-c',
                            'import sys; sys.path.insert(0, "tools"); import i18n, gen_slides; '
                            'print(i18n._head_extras()); print(gen_slides._localized_deck_css())'],
                           cwd=wt, env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout

    def test_html_chrome(self):
        wt = self.tree()
        locale = self.tmp / 'ar.yml'
        locale.write_text('code: ar\nlang: ar\ndir: rtl\n', encoding='utf-8')
        before = {lang: self.css(wt, lang) for lang in ('en', 'ja')}
        self.assertNotIn('[dir=rtl]', self.css(wt, 'ar', locale))
        self.assertFalse(build.setup_rtl_html(config.get_language('ja'), wt))
        self.assertNotIn(build.RTL_HTML_MARK, (wt / 'tools/i18n.py').read_text(encoding='utf-8'))
        ar = config.get_language('ar')
        self.assertTrue(build.setup_rtl_html(ar, wt))
        self.assertTrue(build.setup_rtl_html(ar, wt))            # a second build: once
        for rel in ('tools/i18n.py', 'tools/gen_slides.py'):
            self.assertEqual((wt / rel).read_text(encoding='utf-8').count(build.RTL_HTML_MARK), 2)
        out = self.css(wt, 'ar', locale)
        self.assertIn(rtl.RTL_HTML_CSS, out)
        self.assertIn(rtl.RTL_DECK_CSS, out)
        for lang, text in before.items():                         # left to right: unchanged
            self.assertEqual(self.css(wt, lang), text, lang)
        self.assertIn('[dir=rtl] div.sourceCode, [dir=rtl] pre, [dir=rtl] .cell-output '
                      '{ direction: ltr; text-align: left; }', out)
        self.assertIn('[dir=rtl] .reveal pre { direction: ltr;', out)
        self.assertIn('[dir=rtl] body.nav-sidebar #quarto-sidebar .sidebar-header '
                      '{ left: auto !important; right: 0 !important;', out)
        # every selector is scoped to right-to-left pages, inside @media too
        import re
        for group in re.findall(r'([^{}]+)\{[^{}]*\}', rtl.RTL_HTML_CSS):
            for sel in group.split(','):
                self.assertTrue(sel.strip().startswith('[dir=rtl] '), sel)
        # a tag with the CSS but not the logo rule (d2l-neu PR #357) still
        # gets the hooks; one with the logo rule too (#359) gets none
        i18n_py = wt / 'tools/i18n.py'
        i18n_py.write_text('RTL_HTML_CSS = ""\n', encoding='utf-8')
        self.assertFalse(build.native_rtl_html(wt))
        i18n_py.write_text(f'RTL_HTML_CSS = "{rtl.RTL_LOGO_MARK}"\n', encoding='utf-8')
        self.assertFalse(build.setup_rtl_html(ar, wt))

    def test_references_title(self):
        wt = self.tree()
        qmd = wt / 'references.qmd'
        english = qmd.read_text(encoding='utf-8')
        self.assertTrue(english.startswith(build.REFS_TITLE))
        ar = config.get_language('ar')
        self.assertIsNone(build.setup_references(ar, wt))          # no strings.yml
        ar.root.mkdir(parents=True)
        (ar.root / 'strings.yml').write_text('dir: rtl\npdf.references: "المراجع"\n',
                                             encoding='utf-8')
        self.assertEqual(build.setup_references(ar, wt), 'المراجع')
        self.assertEqual(build.setup_references(ar, wt), 'المراجع')   # once
        self.assertEqual(qmd.read_text(encoding='utf-8'),
                         english.replace('# References ', '# المراجع ', 1))
        (ar.root / 'strings.yml').write_text('pdf.references: References\n', encoding='utf-8')
        qmd.write_text(english, encoding='utf-8')
        self.assertIsNone(build.setup_references(ar, wt))
        self.assertEqual(qmd.read_text(encoding='utf-8'), english)


if __name__ == '__main__':
    unittest.main()
