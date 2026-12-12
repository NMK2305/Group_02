"""Offline tests for downloads, the public loader and real benchmark archives."""

import hashlib
import io
import os
import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from scipy import sparse

from src.data import DATASETS, load_dataset, normalize_adjacency, validate_dataset
from src.data.download import download


def fixture():
    """Return an in-memory ADGC graph with a duplicate direction and an isolate."""
    data = io.BytesIO()
    np.savez(
        data,
        demo_adj=[[1, 2, 0], [1, 0, 0], [0, 0, 0]],
        demo_feat=[[1, 0], [0, 3], [2, 1]],
        demo_label=[1, 0, 1],
    )
    return data.getvalue()


class DatasetTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.payload = fixture()
        self.spec = replace(
            DATASETS["dblp"],
            name="demo",
            filename="demo.zip",
            sha256=hashlib.sha256(self.payload).hexdigest(),
            nodes=3,
            features=2,
            classes=2,
            edges=1,
            paper_edges=1,
        )
        registry = patch.dict(DATASETS, demo=self.spec)
        registry.start()
        self.addCleanup(registry.stop)

    def prepare(self):
        with patch("src.data.download.urlopen", return_value=io.BytesIO(self.payload)):
            return load_dataset("DEMO", root=self.root)

    def test_download_cache_and_refresh(self):
        graph = self.prepare()
        np.testing.assert_array_equal(graph.labels, [1, 0, 1])
        np.testing.assert_array_equal(
            graph.features.toarray(), [[1, 0], [0, 3], [2, 1]]
        )
        np.testing.assert_array_equal(
            graph.adjacency.toarray(), [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
        )
        with patch("src.data.dataset._decode", side_effect=AssertionError):
            cached = load_dataset("demo", root=self.root, offline=True)
        self.assertEqual((graph.features != cached.features).nnz, 0)
        cache = next((self.root / "processed").glob("*.npz"))
        cache.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "--refresh"):
            load_dataset("demo", root=self.root, offline=True)
        rebuilt = load_dataset("demo", root=self.root, refresh=True, offline=True)
        self.assertEqual(rebuilt.edges, 1)

    def test_offline_and_unknown_dataset(self):
        with patch("src.data.download.urlopen", side_effect=AssertionError):
            with self.assertRaises(FileNotFoundError):
                load_dataset("demo", root=self.root, offline=True)
            with self.assertRaisesRegex(ValueError, "Unknown dataset"):
                load_dataset("bad", root=self.root)

    def test_invalid_download_is_not_published(self):
        with patch("src.data.download.urlopen", return_value=io.BytesIO(b"<html>")):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                download(self.spec, self.root)
        self.assertEqual(list((self.root / "raw").iterdir()), [])

    def test_modified_raw_archive_fails_even_with_cache(self):
        self.prepare()
        (self.root / "raw" / self.spec.filename).write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_dataset("demo", root=self.root, offline=True)

    def test_paper_discrepancy_does_not_relax_source_validation(self):
        graph = self.prepare()
        different = replace(graph, spec=replace(self.spec, paper_edges=2))
        with self.assertWarnsRegex(UserWarning, "Table 2"):
            validate_dataset(different)
        with self.assertRaisesRegex(ValueError, "Table 2"):
            validate_dataset(different, strict_paper=True)
        with self.assertRaisesRegex(ValueError, "edges"):
            validate_dataset(replace(graph, spec=replace(self.spec, edges=2)))

    def test_reject_invalid_arrays(self):
        graph = self.prepare()
        for bad in [
            replace(graph, features=graph.features[:2]),
            replace(graph, labels=np.array([0, 2, 0])),
            replace(graph, adjacency=sparse.triu(graph.adjacency, format="csr")),
            replace(graph, adjacency=graph.adjacency * 2),
        ]:
            with self.subTest(), self.assertRaises(ValueError):
                validate_dataset(bad)

    def test_wiki_indexes_labels_by_node_id(self):
        path = self.root / "raw" / "wiki.zip"
        path.parent.mkdir()
        features = io.BytesIO()
        sparse.save_npz(features, sparse.csr_matrix([[2, 1], [0, 1], [1, 1]]))
        with ZipFile(path, "w") as z:
            z.writestr("wiki.attr/attrs.npz", features.getvalue())
            z.writestr("wiki.attr/edgelist.txt", "0 1\n1 0\n")
            z.writestr("wiki.attr/labels.txt", "2 1\n0 2\n1 1\n")
        spec = replace(
            self.spec,
            name="wiki",
            format="wiki-attr",
            filename=path.name,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        with patch.dict(DATASETS, wiki=spec):
            g = load_dataset("wiki", root=self.root, offline=True)
        np.testing.assert_array_equal(g.labels, [1, 0, 0])


@unittest.skipUnless(
    os.environ.get("DCRN_TEST_DATA") == "1", "requires all seven local archives"
)
class BenchmarkTests(unittest.TestCase):
    def test_all_archives(self):
        """Rebuild and reload every graph offline, checking Table 2 independently."""
        expected = {
            "dblp": (4057, 334, 3528, 4),
            "cite": (3327, 3703, 4552, 6),
            "acm": (3025, 1870, 13128, 3),
            "amap": (7650, 745, 119081, 8),
            "pubmed": (19717, 500, 44325, 3),
            "corafull": (19793, 8710, 63421, 70),
            "wiki": (2405, 4973, 11596, 17),
        }
        self.assertEqual(set(DATASETS), set(expected))
        for name, (n, d, e, c) in expected.items():
            with self.subTest(dataset=name):
                if name == "pubmed":
                    with self.assertWarnsRegex(UserWarning, "44324.*44325"):
                        g = load_dataset(name, offline=True, refresh=True)
                    with self.assertRaisesRegex(ValueError, "44324.*44325"):
                        load_dataset(name, offline=True, strict_paper=True)
                    np.testing.assert_allclose(g.features.sum(axis=1), 1, atol=1e-5)
                    self.assertEqual(g.edges, e - 1)
                else:
                    g = load_dataset(
                        name, offline=True, refresh=True, strict_paper=True
                    )
                    self.assertEqual(g.edges, e)
                self.assertEqual(g.features.shape, (n, d))
                self.assertEqual(len(np.unique(g.labels)), c)
                self.assertEqual(g.spec.paper_edges, None if name == "wiki" else e)
                self.assertTrue(sparse.isspmatrix_csr(g.adjacency))
                np.testing.assert_allclose(
                    normalize_adjacency(g.adjacency).sum(axis=1), 1, atol=1e-5
                )
                with (
                    self.assertWarns(UserWarning) if name == "pubmed" else nullcontext()
                ):
                    cached = load_dataset(name, offline=True)
                self.assertEqual((g.adjacency != cached.adjacency).nnz, 0)
                self.assertEqual((g.features != cached.features).nnz, 0)
                np.testing.assert_array_equal(g.labels, cached.labels)
