import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class OverviewTest(unittest.TestCase):
    def overview(self, csv):
        app = AppTest.from_file(str(Path(__file__).with_name("datalens_app.py")), default_timeout=45)
        app.run()
        app.file_uploader[0].upload("sample.csv", csv, "text/csv").run()
        next(b for b in app.button if "Go to Overview" in b.label).click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Dataset Profile" in m.value for m in app.markdown))
        return app

    def test_text_only_csv(self):
        app = self.overview(b"name\nAlice\nBob\n")
        self.assertTrue(any("No numeric columns" in m.value for m in app.info))
        self.assertFalse(any('class="metric-card ' in m.value for m in app.markdown))

    def test_numeric_csv(self):
        app = self.overview(b"name,count\nAlice,2\nBob,3\n")
        self.assertTrue(any('class="metric-label">count<' in m.value for m in app.markdown))
