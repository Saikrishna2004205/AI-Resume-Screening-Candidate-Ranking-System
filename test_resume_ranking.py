import unittest
from io import BytesIO

import numpy as np
from PyPDF2 import PdfWriter
from streamlit.testing.v1 import AppTest

from resume_ranking import extract_text_from_pdf, rank_resumes


class RankingTests(unittest.TestCase):
    job = "Python SQL"

    def test_original_bug_adding_either_duplicate_keeps_existing_scores(self):
        baseline = rank_resumes(self.job, ["Python", "SQL"])
        np.testing.assert_allclose(baseline, [2**-0.5, 2**-0.5])
        for extra in ["Python", "SQL", "Marketing Excel"]:
            with self.subTest(extra=extra):
                extended = rank_resumes(self.job, ["Python", "SQL", extra])
                np.testing.assert_allclose(extended[:2], baseline, atol=1e-12)

    def test_batch_order_does_not_change_individual_scores(self):
        original = rank_resumes(self.job, ["Python", "Python SQL", "Marketing"])
        reordered = rank_resumes(self.job, ["Marketing", "Python", "Python SQL"])
        np.testing.assert_allclose(reordered, original[[2, 0, 1]])

    def test_exact_match_and_no_match(self):
        scores = rank_resumes(self.job, ["Python SQL", "Marketing", ""])
        np.testing.assert_allclose(scores, [1, 0, 0], atol=1e-12)

    def test_empty_batch(self):
        self.assertEqual(len(rank_resumes(self.job, [])), 0)

    def test_empty_job_vocabulary(self):
        with self.assertRaisesRegex(ValueError, "searchable words"):
            rank_resumes("!!!", ["Python"])

    def test_blank_pdf_does_not_produce_fake_text(self):
        writer = PdfWriter()
        writer.add_blank_page(width=100, height=100)
        pdf = BytesIO()
        writer.write(pdf)
        pdf.seek(0)
        self.assertEqual(extract_text_from_pdf(pdf).strip(), "")

    def test_streamlit_entry_point_loads(self):
        app = AppTest.from_file("resume_ranking.py").run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.text_area[0].label, "Enter the job description")
        self.assertIn("fixed job-description vocabulary", app.caption[0].value)


if __name__ == "__main__":
    unittest.main()
