"""Offline regression tests for the official IWSLT ZIP/XML reader.

Run from the repository root: python -B -m unittest pipeline.test_data
"""
import io
import unittest
from zipfile import ZipFile

from .data import read_iwslt_zip


def archive(source, target, subset='dev2010'):
    buffer = io.BytesIO()
    with ZipFile(buffer, 'w') as zipped:
        for language, xml in [('zh', source), ('en', target)]:
            zipped.writestr(f'zh-en/IWSLT17.TED.{subset}.zh-en.{language}.xml', xml)
    buffer.seek(0)
    return buffer


class IwsltZipTests(unittest.TestCase):
    def test_aligns_by_document_and_segment_and_decodes_xml(self):
        source = '<mteval><doc docid="a"><seg id="1">first &amp; second</seg></doc><doc docid="b"><seg id="1">third</seg></doc></mteval>'
        target = '<mteval><doc docid="b"><seg id="1">three</seg></doc><doc docid="a"><seg id="1">one <b>and</b> two</seg></doc></mteval>'
        rows, members = read_iwslt_zip(archive(source, target), 'validation')
        self.assertEqual([(r['source'], r['reference']) for r in rows],
                         [('first & second', 'one and two'), ('third', 'three')])
        self.assertEqual(rows[0]['id'], 'iwslt2017-validation-000000')
        self.assertEqual(len(members), 2)

    def test_rejects_unmatched_segments(self):
        with self.assertRaisesRegex(ValueError, 'Unmatched'):
            read_iwslt_zip(archive('<doc docid="a"><seg id="1">a</seg></doc>',
                                   '<doc docid="a"><seg id="2">b</seg></doc>'), 'validation')

    def test_rejects_duplicate_and_missing_ids(self):
        for xml in ['<doc docid="a"><seg id="1">a</seg><seg id="1">b</seg></doc>',
                    '<doc><seg id="1">a</seg></doc>']:
            with self.subTest(xml=xml), self.assertRaisesRegex(ValueError, 'Missing or duplicate'):
                read_iwslt_zip(archive(xml, xml), 'validation')

    def test_rejects_empty_xml(self):
        with self.assertRaisesRegex(ValueError, 'No IWSLT segments'):
            read_iwslt_zip(archive('<mteval/>', '<mteval/>'), 'validation')

    def test_does_not_fall_back_to_validation_for_missing_test(self):
        xml = '<doc docid="a"><seg id="1">a</seg></doc>'
        with self.assertRaises(KeyError):
            read_iwslt_zip(archive(xml, xml), 'test')

    def test_rejects_training_split(self):
        with self.assertRaisesRegex(ValueError, 'Unsupported'):
            read_iwslt_zip(io.BytesIO(), 'train')


if __name__ == '__main__':
    unittest.main()
