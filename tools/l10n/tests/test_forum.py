"""Forum link swap for `forum: own` languages (forum.py)."""

import json
import tempfile
import unittest
from pathlib import Path

from l10n import config, forum

TABBED = """:begin_tab:`mxnet`
[Discussions](https://d2l.discourse.group/t/26)
:end_tab:

:begin_tab:`pytorch`
[Discussions](https://discuss.d2l.ai/t/27)
:end_tab:

:begin_tab:`jax`
[Discussions](https://d2l.discourse.group/t/17966)
:end_tab:
"""


class ForumTest(unittest.TestCase):
    def test_swap_and_passthrough(self):
        out, s, k = forum.swap('[Discussions](https://d2l.discourse.group/t/5)\n'
                               '[Discussions](https://d2l.discourse.group/t/6)', {5: 99})
        self.assertEqual((s, k), (1, 1))
        self.assertIn('/t/99)', out)
        self.assertIn('/t/6)', out)
        self.assertEqual(forum.swap('no links', {5: 9}), ('no links', 0, 0))

    def test_tabbed_page(self):
        out, s, k = forum.swap(TABBED, {26: 1745, 27: 1747})
        self.assertEqual((s, k), (2, 1))
        self.assertIn('https://d2l.discourse.group/t/1745)', out)
        self.assertIn('https://discuss.d2l.ai/t/1747)', out)
        self.assertIn('t/17966)', out)
        self.assertEqual(out.count(':begin_tab:'), 3)

    def test_no_prefix_confusion(self):
        out, _, _ = forum.swap('https://d2l.discourse.group/t/26 and /t/261', {26: 1})
        self.assertEqual(out, 'https://d2l.discourse.group/t/1 and /t/261')

    def test_apply_worktree(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / 'chapter_a').mkdir()
            (d / 'chapter_a' / 'x.md').write_text(TABBED)
            (d / 'forum.json').write_text(json.dumps(
                {'topics': {'26': {'zz': 7}, '17966': {'zz': 8}}}))
            lang = SimpleNamespace(code='zz', root=d, forum='own')
            self.assertEqual(forum.apply(lang, d), (2, 1))
            text = (d / 'chapter_a' / 'x.md').read_text()
            self.assertIn('/t/7)', text)
            self.assertIn('/t/8)', text)
            lang.forum = 'english'
            self.assertIsNone(forum.apply(lang, d))

    def test_zh_table_schema(self):
        lang = config.get_language('zh')
        self.assertEqual(lang.forum, 'own')
        raw = json.loads((lang.root / 'forum.json').read_text(encoding='utf-8'))
        for k, v in raw['topics'].items():
            self.assertTrue(k.isdigit(), k)
            self.assertIsInstance(v['zh'], int)
            self.assertIn(v['category'], range(16, 23))
        table = forum.load_table(lang)
        self.assertEqual(len(table), len(raw['topics']))
        self.assertTrue(all(isinstance(a, int) and isinstance(b, int) for a, b in table.items()))
        self.assertEqual(table[26], 1745)


if __name__ == '__main__':
    unittest.main()
