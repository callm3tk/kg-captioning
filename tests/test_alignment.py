"""Evaluation and generation boundary regression tests."""
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from experiments.dataset import verify_dataset_alignment as alignment
from experiments.dataset.match_vg_coco import geometry, box
from kg_captioning.graph.normalize_graph import normalize
from experiments.dataset.verify_dataset_alignment import references


class Alignment(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / 'captions_val2014.json'
        self.images = [dict(coco_id=2, vg_image_id=4, coco_split='val2014', caption_count=2)]

    def read(self, ids):
        rows = [dict(image_id=2, id=i, caption='Same.') for i in ids]
        self.file.write_text(json.dumps(dict(annotations=rows)))
        return list(references(self.images, [self.file]))

    def test_build_references_preserves_existing_annotations(self):
        expected = self.read([10, 11])
        base = self.file.parent
        frozen = base / "alignment"
        (base / "matched_images.jsonl").write_text(json.dumps(self.images[0]) + "\n")
        with patch.multiple(alignment, OUT=base, FROZEN=frozen, CAPS=[self.file]):
            alignment.build_references()
            captions = frozen / "matched_captions.jsonl"
            self.assertEqual(list(alignment.rows(captions)), expected)
            annotated = [dict(row, grounded_chunks=1) for row in expected]
            captions.write_text("".join(json.dumps(row) + "\n" for row in annotated))
            alignment.build_references()
            self.assertEqual(list(alignment.rows(captions)), annotated)

    def test_distinct_ids_preserved(self):
        result = self.read([1, 2])
        self.assertEqual([r['caption_id'] for r in result], [1, 2])
        self.assertEqual(set(result[0]), {'vg_image_id','coco_id','coco_split','caption_id','caption'})

    def test_duplicate_id(self):
        with self.assertRaises(ValueError):
            self.read([1, 1])

    def test_missing_caption(self):
        with self.assertRaises(ValueError):
            self.read([1])

    def test_wrong_split(self):
        self.images[0]['coco_split'] = 'train2014'
        with self.assertRaises(ValueError):
            self.read([1, 2])

    def test_ambiguous_pair(self):
        self.images.append(dict(self.images[0], vg_image_id=5))
        with self.assertRaises(ValueError):
            self.read([1, 2])

    def test_kg_direction_and_no_reference_fields(self):
        raw = dict(image_id=4, caption='DO_NOT_USE', objects=[
            dict(object_id=8, names=['person']), dict(object_id=3, names=['hat'])],
            relationships=[dict(subject_id=8, object_id=3, predicate='wearing')])
        graph = normalize(raw, Counter(), Counter(), [])
        self.assertNotIn('DO_NOT_USE', json.dumps(graph))
        edge, = graph['relationships']
        self.assertEqual((edge['subject_id'], edge['predicate'], edge['object_id']), (8, 'wear', 3))

    def test_geometry(self):
        for c,status in [([800,400],'same_size'),([400,200],'resize_candidate'),
                         ([400,800],'possible_rotation'),([400,300],'aspect_mismatch'),
                         ([0,100],'invalid_dimensions')]:
            self.assertEqual(geometry([800,400],c),status)

    def test_normalization(self):
        vg=box([20,20,40,60],[200,100],True)
        self.assertEqual(vg,('valid',[.1,.2,.3,.8]))
        self.assertEqual(vg,box([10,10,30,40],[100,50]))

    def test_invalid(self):
        for b in [None,[1,2],[-1,2,5,6],[0,0,2,20],[0,0,0,5],[0,0,float('nan'),5]]:
            self.assertIsNone(box(b,[10,10])[1])


if __name__=='__main__':
    unittest.main()
