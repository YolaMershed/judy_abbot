import tempfile
import unittest
from pathlib import Path

from judy_abbot.config import DEFAULT_SOURCES_PATH, ConfigError, load_sources


class TestLoadSources(unittest.TestCase):
    def write_toml(self, text: str) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "sources.toml"
        path.write_text(text, encoding="utf-8")
        return path

    def test_project_sources_file_is_valid(self):
        sources = load_sources(DEFAULT_SOURCES_PATH, include_disabled=True)
        self.assertGreater(len(sources), 0)

    def test_disabled_sources_filtered_by_default(self):
        path = self.write_toml(
            '[[sources]]\nid="a"\nname="A"\nurl="https://a.example/feed"\n'
            '[[sources]]\nid="b"\nname="B"\nurl="https://b.example/feed"\nenabled=false\n'
        )
        self.assertEqual([s.id for s in load_sources(path)], ["a"])
        self.assertEqual(len(load_sources(path, include_disabled=True)), 2)

    def test_optional_short_name_and_about(self):
        path = self.write_toml('[[sources]]\nid="a"\nname="A"\nurl="https://a.example/feed"\n'
                               'short_name="vLLM"\nabout="مكتبة"\n')
        source = load_sources(path)[0]
        self.assertEqual((source.short_name, source.about), ("vLLM", "مكتبة"))

    def test_default_category(self):
        path = self.write_toml('[[sources]]\nid="a"\nname="A"\nurl="https://a.example/feed"\n')
        self.assertEqual(load_sources(path)[0].category, "general")

    def test_invalid_configs(self):
        bad_configs = [
            '[[sources]]\nid="a"\nname="A"\n',                                   # no url
            '[[sources]]\nid="a"\nname="A"\nurl="ftp://a.example/feed"\n',      # not http
            '[[sources]]\nid="a"\nname="A"\nurl="https://a.example"\n'
            '[[sources]]\nid="a"\nname="B"\nurl="https://b.example"\n',          # duplicate id
            'this is = = not toml',
            '[[sources]]\nid="a"\nname="A"\nurl="https://a.example"\ntype="twitter"\n',  # bad type
        ]
        for text in bad_configs:
            with self.subTest(text=text), self.assertRaises(ConfigError):
                load_sources(self.write_toml(text))

    def test_missing_file(self):
        with self.assertRaises(ConfigError):
            load_sources("does-not-exist.toml")


if __name__ == "__main__":
    unittest.main()
