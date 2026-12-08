import unittest

from l10n.protect import CheckOptions, check_block, tokens
from l10n.pseudo import pseudo

EN = ('We minimize the loss with *stochastic gradient descent* (:numref:`sec_sgd`), which '
      'updates $\\mathbf{w}$ after every minibatch of 256 examples; see '
      '[the code](https://d2l.ai/x.html) and `torch.optim`.')


class TestTokens(unittest.TestCase):
    def test_classes(self):
        toks = [(t.cls, t.text) for t in tokens(EN)]
        self.assertIn(('ref', ':numref:`sec_sgd`'), toks)
        self.assertIn(('math', '$\\mathbf{w}$'), toks)
        self.assertIn(('target', '](https://d2l.ai/x.html)'), toks)
        self.assertIn(('code', '`torch.optim`'), toks)

    def test_escaped_dollar_is_text(self):
        self.assertEqual([t.cls for t in tokens('costs \\$5 and \\$10 per hour')], [])

    def test_alt_text_is_translatable(self):
        a = tokens('<img src="a.png" alt="A cover">')[0].text
        b = tokens('<img src="a.png" alt="表紙">')[0].text
        self.assertEqual(a, b)


class TestCheck(unittest.TestCase):
    def check(self, tr, en=EN, kind='paragraph', **opts):
        return check_block(kind, en, tr, CheckOptions(**opts))

    def test_good_japanese(self):
        tr = ('損失は*確率的勾配降下法*（:numref:`sec_sgd`）で最小化します。この方法では、256 個の例からなる'
              'ミニバッチごとに $\\mathbf{w}$ を更新します。[コード](https://d2l.ai/x.html) と '
              '`torch.optim` を参照してください。')
        self.assertEqual(self.check(tr), ([], []))

    def test_changed_math_and_missing_ref(self):
        tr = 'SGD で $\\mathbf{v}$ を更新します（256）。[コード](https://d2l.ai/x.html) `torch.optim`'
        errors, _ = self.check(tr)
        self.assertTrue(any(e.startswith('math tokens differ') for e in errors))
        self.assertTrue(any(e.startswith('ref tokens differ') for e in errors))

    def test_role_glued_to_next_word(self):
        en = 'We pretrained BERT in :numref:`sec_bert-pretraining` on WikiText-2.'
        bad = '我们在 :numref:`sec_bert-pretraining`WikiText-2 数据集上预训练了 BERT。'
        good = '我们在 :numref:`sec_bert-pretraining` 中的 WikiText-2 数据集上预训练了 BERT。'
        self.assertTrue(any(e.startswith('role glued') for e in self.check(bad, en)[0]))
        self.assertFalse(any(e.startswith('role glued') for e in self.check(good, en)[0]))
        # punctuation after a role is fine (German, Chinese full-width)
        for tr in ('BERT (:numref:`sec_bert-pretraining`), WikiText-2.',
                   'BERT（:numref:`sec_bert-pretraining`）WikiText-2。'):
            self.assertFalse(any(e.startswith('role glued') for e in self.check(tr, en)[0]), tr)

    def test_order_is_warning_by_default(self):
        en = 'Compare $a$ with $b$.'
        tr = '$b$ と $a$ を比べます。'
        self.assertEqual(self.check(tr, en)[0], [])
        self.assertIn('math tokens reordered', self.check(tr, en)[1])
        self.assertIn('math tokens reordered', self.check(tr, en, order='error')[0])

    def test_cjk_adjacent_role(self):
        en = 'See :numref:`sec_sgd` for details.'
        errors, _ = self.check(':numref:`sec_sgd`で詳しく説明します。', en)
        self.assertTrue(any('CJK' in e for e in errors))
        self.assertEqual(self.check(':numref:`sec_sgd` で詳しく説明します。', en)[0], [])
        self.assertEqual(self.check('詳細（:numref:`sec_sgd`）を参照。', en)[0], [])
        self.assertEqual(self.check(':numref:`sec_sgd`で詳しく。', en, cjk_adjacent='off')[0], [])
        errors, _ = self.check('値$x$を使います。', 'Use the value $x$.')
        self.assertTrue(any('CJK' in e for e in errors))

    def test_numbers_and_ranges(self):
        en = 'About 2× faster on 40–55 GPUs.'
        self.assertEqual(self.check('約 2 倍高速です（40〜55 GPU）。', en), ([], []))
        _, w = self.check('高速です。', en)
        self.assertTrue(any(x.startswith('numbers not found') for x in w))

    def test_greek_school_numbers(self):
        en = 'A learning rate of 0.03 yields 92.3% on 10,000 images (1,000,000 samples, \\$2.50).'
        tr = 'Ρυθμός μάθησης 0,03 δίνει 92,3% σε 10.000 εικόνες (1.000.000 δείγματα, \\$2.50).'
        self.assertEqual(self.check(tr, en, decimal='comma', thousands='dot'), ([], []))
        tr_comma = 'Ρυθμός μάθησης 0,03 δίνει 92,3% σε 10.000,5 εικόνες.'
        en_comma = 'A learning rate of 0.03 yields 92.3% on 10,000.5 images.'
        self.assertEqual(self.check(tr_comma, en_comma, decimal='comma', thousands='dot'), ([], []))

    def test_numbers_with_counters(self):
        # digits joined to Korean/Japanese counters are still the same numbers
        self.assertEqual(self.check('크기 3의 커널을 9단계에 걸쳐 적용합니다.', 'Kernels of size 3 over 9 steps.'),
                         ([], []))
        self.assertEqual(self.check('3つのチャネルと 2 個のカーネル。', 'Use 3 channels and 2 kernels.'),
                         ([], []))
        # ...but an identifier like 3D or F1 is still not a number
        self.assertEqual(self.check('3D 畳み込みと F1 スコア。', '3D convolutions and the F1 score.'),
                         ([], []))

    def test_forbidden(self):
        en = 'Let $x$ be 2.'
        self.assertIn('bidi control character', self.check('‏$x$ を 2 とします。', en)[0])
        errors, _ = self.check('$x$2 とします。', en)
        self.assertTrue(any('closing $' in e for e in errors))

    def test_gloss_label_is_warning(self):
        en = 'We surround the input with a border of zeros (*padding*).'
        for tr in ('Rodeamos la entrada con un marco de ceros (*relleno*; en inglés, padding).',
                   'Wir umgeben die Eingabe mit einem Rand aus Nullen (*Auffüllen*, engl. padding).',
                   'Rodeamos la entrada con ceros (en inglés, padding).'):
            err, warn = self.check(tr, en)
            self.assertEqual(err, [], tr)
            self.assertTrue(any('language label' in w for w in warn), tr)
        err, warn = self.check('Rodeamos la entrada con un marco de ceros (*relleno*; padding).', en)
        self.assertFalse(any('language label' in w for w in warn))
        # prose that mentions the language is not a gloss
        err, warn = self.check('Textos en inglés, y más.', 'Text in English, and more.')
        self.assertFalse(any('language label' in w for w in warn))

    def test_structure(self):
        self.assertTrue(self.check('## 損失関数', '# The Loss', 'heading')[0])
        self.assertEqual(self.check('## 損失関数 {.unnumbered}', '## The Loss {.unnumbered}',
                                    'heading'), ([], []))
        self.assertTrue(self.check('| a | b |', '| x | y | z |', 'table_row')[0])
        self.assertTrue(self.check('*強調が閉じない', '*emphasis* here')[0])
        en = '::: {.slide title="The Affine Model" only="pytorch"}'
        self.assertEqual(self.check('::: {.slide title="アフィンモデル" only="pytorch"}', en,
                                    'slide_title'), ([], []))
        self.assertTrue(self.check('::: {.slide title="アフィンモデル"}', en, 'slide_title')[0])

    def test_pseudo_passes(self):
        for kind, en in [('paragraph', EN), ('heading', '## Exercises {.unnumbered}'),
                         ('table_row', '| $|x|$ | `a|b` | 3 |'),
                         ('kicker', '[The Model $f$]{.kicker}'),
                         ('caption', '![A [tiny] plot of $f$.](../img/f.svg){width=50%}'),
                         ('list_item', '1. **Bold** start\n   and more $x$.')]:
            tr = pseudo(kind, en)
            self.assertIn('⟦', tr)
            self.assertEqual(check_block(kind, en, tr), ([], []), (kind, tr))


class GlossaryPresenceTest(unittest.TestCase):
    def test_kept_acronym(self):
        from l10n.glossary import load
        g = load('vi')
        self.assertEqual(g.violations('We train CNNs with SGD.', 'Ta huấn luyện các CNN bằng SGD.'), [])
        self.assertTrue(g.violations('We train CNNs with SGD.', 'Ta huấn luyện các mô hình.'))
        self.assertEqual(g.violations('See *Neural Networks and Deep Learning*.',
                                      'Xem *Neural Networks and Deep Learning*.'), [])
        self.assertTrue(g.violations('Deep neural networks learn.', 'Deep neural networks học.'))

    def test_inflection_and_line_breaks(self):
        from l10n.glossary import _present
        self.assertTrue(_present('champ récepteur', 'les champs récepteurs'))
        self.assertTrue(_present('matriz', 'producto de matrices'))
        self.assertTrue(_present('descenso de gradiente', ' '.join('el descenso de\ngradiente'.split())))
        self.assertTrue(_present('katman', 'gizli katmanları'))
        self.assertTrue(_present('convolução', 'as convoluções'))
        self.assertTrue(_present('şekil', 'tensörün şekli'))
        self.assertTrue(_present('نواة الالتفاف', 'وبنواة الالتفاف'))
        self.assertTrue(_present('طبقة', 'الطبقات'))
        self.assertTrue(_present('卷积', '卷积层'))
        self.assertTrue(_present('πίνακας', 'γινόμενο πινάκων'))
        self.assertTrue(_present('παράμετρος', 'ενημέρωση των παραμέτρων'))
        self.assertTrue(_present('επίπεδο', 'στα επόμενα επίπεδα των επιπέδων'))
        self.assertFalse(_present('loi normale', 'une loi uniforme'))
        self.assertFalse(_present('red', 'una capa'))

    def test_turkish_case_folding_and_vi_nfc(self):
        import unicodedata
        from l10n.glossary import load
        gtr = load('tr')
        self.assertEqual(gtr.violations('Initialization and trace of gradient descent.',
                                        'Gradyan İnişi İçin İlkleme ve İz'), [])
        self.assertEqual(gtr.violations('Beam search and forward pass.',
                                        'Işın Arama ve İleri Geçiş'), [])
        gvi = load('vi')
        nfd = unicodedata.normalize('NFD', 'Ta dùng hạ gradient trên tầng tích chập.')
        self.assertEqual(gvi.violations('We use gradient descent on a convolutional layer.', nfd), [])

    def test_turkish_role_apostrophe_and_vietnamese_tone_and_nfc(self):
        import unicodedata
        en = 'In :numref:`fig_x` and (§{sec_blocks}), we apply normalization.'
        err, _ = check_block('paragraph', en, ":numref:`fig_x`'de ve (§{sec_blocks}'te) normalleştirme.",
                             CheckOptions(role_apostrophe='error'))
        self.assertTrue(any('suffix or apostrophe' in e for e in err))
        self.assertEqual(check_block('paragraph', en,
                                     ':numref:`fig_x` içinde ve (§{sec_blocks}) normalleştirme.',
                                     CheckOptions(role_apostrophe='error')), ([], []))
        nfd_tr = unicodedata.normalize('NFD', 'Phép chuẩn hóa trong :numref:`fig_x` (§{sec_blocks}).')
        err_nfc, _ = check_block('paragraph', en, nfd_tr, CheckOptions(nfc='error'))
        self.assertTrue(any('NFC' in e for e in err_nfc))
        _, warn_vt = check_block('paragraph', 'Coordinate normalization and powers.',
                                 'Phép chuẩn hoá toạ độ và luỹ thừa.',
                                 CheckOptions(vi_tone='warning'))
        self.assertTrue(any('new-style Vietnamese tone' in w for w in warn_vt))
        self.assertEqual(check_block('paragraph', 'Coordinate normalization, math, and value.',
                                     'Phép chuẩn hóa tọa độ, hoàn toàn toán học và quý giá.',
                                     CheckOptions(vi_tone='warning')), ([], []))
        _, warn_gl = check_block('paragraph', 'Padding adds zeros.',
                                 'Phép đệm (tiếng Anh: padding) thêm số không.')
        self.assertTrue(any('language label' in w for w in warn_gl))

    def test_french_apostrophe_and_hyphen_inflection(self):
        from l10n.glossary import _present, load
        self.assertTrue(_present("jeu d'entraînement", "les jeux d'entraînement"))
        self.assertTrue(_present("fonction d'activation", "des fonctions d'activation"))
        self.assertTrue(_present("classe d'hypothèses", "plusieurs classes d’hypothèses"))
        self.assertTrue(_present("porte d'oubli", "les portes d'oubli et d'entrée"))
        self.assertTrue(_present("écart-type", "les écarts-types empiriques"))
        self.assertTrue(_present("mini-lot", "par mini-lots de 256 exemples"))
        self.assertTrue(_present("taux d'apprentissage", "le taux d’apprentissage"))
        gfr = load('fr')
        self.assertEqual(
            gfr.violations('The hypothesis class, forget gate, and standard deviation.',
                           "Les classes d’hypothèses, les portes d'oubli et les écarts-types."),
            [])

    def test_french_punctuation_nbsp(self):
        from l10n.protect import nbsp
        src = ('Deux principes : « convolution » ; pourquoi `corr2d` ? '
               'Gain de 45 % sur 10 000 images (p. ex. $f : X \\to Y$) !')
        out = nbsp(src, punctuation='french')
        self.assertEqual(
            out,
            'Deux principes\u00a0: «\u00a0convolution\u00a0»\u202f; pourquoi `corr2d`\u202f? '
            'Gain de 45\u00a0% sur 10\u00a0000 images (p.\u00a0ex. $f : X \\to Y$)\u202f!')
        self.assertEqual(
            nbsp('**Convergence :** voir « $x$ ».', punctuation='french'),
            '**Convergence\u00a0:** voir «\u00a0$x$\u00a0».')
        self.assertEqual(
            nbsp('::: {.slide title="Que veut dire « profond » ?"}', punctuation='french'),
            '::: {.slide title="Que veut dire «\u00a0profond\u00a0»\u202f?"}')
        table = '| Nom | Valeur |\n| :--- | :---: |\n| a | `x : y ? z : w` |'
        self.assertEqual(nbsp(table, punctuation='french'), table)
        self.assertEqual(nbsp('::: {.cols .vc}', punctuation='french'), '::: {.cols .vc}')
        self.assertEqual(nbsp(': Légende : détail.', punctuation='french'),
                         ': Légende\u00a0: détail.')


if __name__ == '__main__':
    unittest.main()
